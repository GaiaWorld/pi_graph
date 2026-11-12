//! Shared enum expansion; generated borrows are always reborrowed through the receiver.
use super::ModelKind;
use heck::ToSnakeCase;
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use std::collections::HashSet;
use syn::{
    parse_quote, spanned::Spanned, visit_mut::VisitMut, Data, DeriveInput, Fields, Ident, Lifetime,
    Path, Type,
};

// 根导出原样传入编译器 token；转换及角色映射在此完成，生成协议经配对壳调用。
pub(crate) fn node_ext(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    super::derive(input.into(), ModelKind::Node).into()
}

pub(crate) fn edge_ext(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    super::derive(input.into(), ModelKind::Edge).into()
}

pub(super) fn derive(input: TokenStream, _kind: ModelKind) -> TokenStream {
    syn::parse2(input)
        .and_then(expand)
        .unwrap_or_else(|e| e.into_compile_error())
}

fn plain(id: &Ident) -> String {
    id.to_string().trim_start_matches("r#").to_owned()
}

fn reserve(names: &mut HashSet<String>, name: &Ident) -> syn::Result<()> {
    if names.insert(plain(name)) {
        Ok(())
    } else {
        Err(syn::Error::new(
            name.span(),
            format!("generated name collision: {}", name),
        ))
    }
}

fn runtime(input: &DeriveInput) -> syn::Result<Path> {
    let mut path = None;
    for attr in &input.attrs {
        if attr.path().is_ident("graph") {
            let mut count = 0;
            attr.parse_nested_meta(|meta| {
                count += 1;
                if !meta.path.is_ident("core") {
                    return Err(meta.error("unsupported graph parameter"));
                }
                if path.is_some() {
                    return Err(meta.error("duplicate graph core parameter"));
                }
                path = Some(meta.value()?.parse::<Path>()?);
                Ok(())
            })?;
            if count == 0 {
                return Err(syn::Error::new_spanned(attr, "expected graph(core = path)"));
            }
        }
    }
    if let Some(path) = path {
        return Ok(path);
    }
    match proc_macro_crate::crate_name("pi_graph_core") {
        Ok(proc_macro_crate::FoundCrate::Itself) => Ok(parse_quote!(crate)),
        Ok(proc_macro_crate::FoundCrate::Name(name)) => {
            let name = if name == "pi_graph_core" {
                "graph_core".into()
            } else {
                name.replace('-', "_")
            };
            let id = syn::parse_str::<Ident>(&name)
                .or_else(|_| syn::parse_str::<Ident>(&format!("r#{}", name)))?;
            Ok(parse_quote!(::#id))
        }
        Err(e) => Err(syn::Error::new(input.ident.span(), e.to_string())),
    }
}

// Walk nested types, qualified associated types, generic bounds and const expressions.
struct Rebind {
    model: Type,
    error: Option<syn::Error>,
}

// Macro input is opaque: inspect identifiers only, never parse or rewrite its tokens.
fn macro_self_span(tokens: TokenStream) -> Option<Span> {
    for token in tokens {
        match token {
            proc_macro2::TokenTree::Ident(id) if id == "Self" => return Some(id.span()),
            proc_macro2::TokenTree::Group(group) => {
                if let Some(span) = macro_self_span(group.stream()) {
                    return Some(span);
                }
            }
            _ => {}
        }
    }
    None
}

impl VisitMut for Rebind {
    fn visit_macro_mut(&mut self, mac: &mut syn::Macro) {
        if let Some(span) = macro_self_span(mac.tokens.clone()) {
            let error = syn::Error::new(
                span,
                "Self in macro tokens is unsupported; use the explicit enum type instead",
            );
            if let Some(existing) = &mut self.error {
                existing.combine(error);
            } else {
                self.error = Some(error);
            }
        }
    }
    fn visit_type_mut(&mut self, ty: &mut Type) {
        syn::visit_mut::visit_type_mut(self, ty);
        if let Type::Path(p) = ty {
            if p.qself.is_none() && p.path.segments.first().is_some_and(|s| s.ident == "Self") {
                if p.path.segments.len() == 1 {
                    *ty = self.model.clone();
                } else {
                    let tail: syn::punctuated::Punctuated<_, syn::Token![::]> =
                        p.path.segments.iter().skip(1).cloned().collect();
                    let model = &self.model;
                    *ty = parse_quote!(<#model>::#tail);
                }
            }
        }
    }
    fn visit_expr_path_mut(&mut self, p: &mut syn::ExprPath) {
        syn::visit_mut::visit_expr_path_mut(self, p);
        if p.qself.is_none()
            && p.path.segments.first().is_some_and(|s| s.ident == "Self")
            && p.path.segments.len() > 1
        {
            let tail: syn::punctuated::Punctuated<_, syn::Token![::]> =
                p.path.segments.iter().skip(1).cloned().collect();
            let model = &self.model;
            *p = parse_quote!(<#model>::#tail);
        }
    }
}
struct Lifetimes(HashSet<String>);
impl VisitMut for Lifetimes {
    fn visit_lifetime_mut(&mut self, lt: &mut Lifetime) {
        self.0.insert(lt.ident.to_string());
    }
}

fn expand(mut input: DeriveInput) -> syn::Result<TokenStream> {
    let core = runtime(&input)?;
    let Data::Enum(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "NodeExt/EdgeExt require an enum",
        ));
    };
    for v in &data.variants {
        for attr in v.attrs.iter().chain(v.fields.iter().flat_map(|f| &f.attrs)) {
            if attr.path().is_ident("graph") {
                return Err(syn::Error::new_spanned(
                    attr,
                    "graph is only supported on the enum",
                ));
            }
        }
    }
    let name = input.ident.clone();
    let vis = input.vis.clone();
    let original_generics = input.generics.clone();
    let (_, args, _) = original_generics.split_for_impl();
    let model: Type = parse_quote!(#name #args);
    let mut lifetimes = Lifetimes(HashSet::new());
    lifetimes.visit_derive_input_mut(&mut input);
    let mut lt_name = "__graph".to_owned();
    while lifetimes.0.contains(&lt_name) {
        lt_name.push('_');
    }
    let lt = Lifetime::new(&format!("'{}", lt_name), Span::mixed_site());
    let mut rebinder = Rebind {
        model: model.clone(),
        error: None,
    };
    rebinder.visit_generics_mut(&mut input.generics);
    if let Data::Enum(data) = &mut input.data {
        for variant in &mut data.variants {
            for field in &mut variant.fields {
                rebinder.visit_type_mut(&mut field.ty);
            }
        }
    }
    if let Some(error) = rebinder.error {
        return Err(error);
    }
    let Data::Enum(data) = &input.data else {
        unreachable!()
    };
    let generics = &input.generics;
    let (ig, tg, wc) = generics.split_for_impl();
    let mut view_generics = generics.clone();
    view_generics.params.insert(0, parse_quote!(#lt));
    view_generics
        .make_where_clause()
        .predicates
        .push(parse_quote!(#model: #lt));
    let (vig, vtg, vwc) = view_generics.split_for_impl();
    let params = &view_generics.params;
    let generic_args: Vec<TokenStream> = generics
        .params
        .iter()
        .map(|p| match p {
            syn::GenericParam::Lifetime(p) => {
                let l = &p.lifetime;
                quote!(#l)
            }
            syn::GenericParam::Type(p) => {
                let i = &p.ident;
                quote!(#i)
            }
            syn::GenericParam::Const(p) => {
                let i = &p.ident;
                quote!(#i)
            }
        })
        .collect();
    let label = format_ident!("{}Label", plain(&name), span = name.span());
    let mut items = HashSet::new();
    reserve(&mut items, &name)?;
    reserve(&mut items, &label)?;
    // Generic type/const names are in scope in view impls; avoid shadowing generated types.
    for p in &generics.params {
        match p {
            syn::GenericParam::Type(p) => {
                reserve(&mut items, &p.ident)?;
            }
            syn::GenericParam::Const(p) => {
                reserve(&mut items, &p.ident)?;
            }
            _ => {}
        }
    }
    let mut methods = HashSet::from(["label".into()]);
    let mut labels = Vec::new();
    let mut label_arms = Vec::new();
    let mut generated = Vec::new();
    let mut access = Vec::new();
    for variant in &data.variants {
        let v = &variant.ident;
        labels.push(v);
        let prefix = format!("{}{}", plain(&name), plain(v));
        let marker = format_ident!("{}", prefix, span = v.span());
        let ref_name = format_ident!("{}Ref", prefix, span = v.span());
        let mut_name = format_ident!("{}Mut", prefix, span = v.span());
        for id in [&marker, &ref_name, &mut_name] {
            reserve(&mut items, id)?;
        }
        let snake = plain(v).to_snake_case();
        let is = format_ident!("is_{}", snake, span = v.span());
        let as_ref = format_ident!("as_{}", snake, span = v.span());
        let as_mut = format_ident!("as_{}_mut", snake, span = v.span());
        for id in [&is, &as_ref, &as_mut] {
            reserve(&mut methods, id)?;
        }
        let bindings: Vec<_> = variant
            .fields
            .iter()
            .enumerate()
            .map(|(i, f)| {
                let mut binding = format!("__field_{}", i);
                while items.contains(&binding) {
                    binding.push('_');
                }
                Ident::new(&binding, f.span())
            })
            .collect();
        let members: Vec<_> = variant
            .fields
            .iter()
            .enumerate()
            .map(|(i, f)| {
                f.ident
                    .clone()
                    .map(syn::Member::Named)
                    .unwrap_or_else(|| syn::Member::Unnamed(i.into()))
            })
            .collect();
        let pattern = match &variant.fields {
            Fields::Named(_) => quote!(Self::#v { #(#members: #bindings),* }),
            Fields::Unnamed(_) => quote!(Self::#v ( #(#bindings),* )),
            Fields::Unit => quote!(Self::#v),
        };
        let test_pattern = match &variant.fields {
            Fields::Named(_) => quote!(Self::#v { .. }),
            Fields::Unnamed(_) => quote!(Self::#v(..)),
            Fields::Unit => quote!(Self::#v),
        };
        label_arms.push(quote!(#test_pattern => #label::#v));
        let types: Vec<_> = variant.fields.iter().map(|f| &f.ty).collect();
        let mut getters = Vec::new();
        let mut setters = Vec::new();
        let mut field_methods = HashSet::new();
        for (i, f) in variant.fields.iter().enumerate() {
            let getter = f
                .ident
                .clone()
                .unwrap_or_else(|| format_ident!("field_{}", i));
            let setter = format_ident!("{}_mut", plain(&getter), span = f.span());
            reserve(&mut field_methods, &getter)?;
            reserve(&mut field_methods, &setter)?;
            let binding = &bindings[i];
            let ty = &f.ty;
            getters.push(quote!(#vis fn #getter(&self) -> &#ty { &*self.#binding }));
            setters.push(quote!(#vis fn #setter(&mut self) -> &mut #ty { &mut *self.#binding }));
        }
        generated.push(quote! {
            #vis struct #marker;
            #vis struct #ref_name <#params> #vwc {
                #(#bindings: &#lt #types,)*
                __model: ::core::marker::PhantomData<&#lt #model>,
            }
            #vis struct #mut_name <#params> #vwc {
                #(#bindings: &#lt mut #types,)*
                __model: ::core::marker::PhantomData<&#lt mut #model>,
            }
            impl #vig #ref_name #vtg #vwc { #(#getters)* }
            impl #vig #mut_name #vtg #vwc { #(#getters)* #(#setters)* }
            impl #ig #core::Project<#marker> for #name #tg #wc {
                type Output<#lt> = #ref_name<#lt, #(#generic_args),*> where Self: #lt;
                fn project(&self) -> ::core::option::Option<Self::Output<'_>> { self.#as_ref() }
            }
            impl #ig #core::ProjectMut<#marker> for #name #tg #wc {
                type OutputMut<#lt> = #mut_name<#lt, #(#generic_args),*> where Self: #lt;
                fn project_mut(&mut self) -> ::core::option::Option<Self::OutputMut<'_>> { self.#as_mut() }
            }
        });
        access.push(quote! {
            #vis fn #is(&self) -> ::core::primitive::bool { ::core::matches!(self, #test_pattern) }
            #vis fn #as_ref(&self) -> ::core::option::Option<#ref_name<'_, #(#generic_args),*>> {
                match self {
                    #pattern => ::core::option::Option::Some(#ref_name { #(#bindings,)* __model: ::core::marker::PhantomData }),
                    _ => ::core::option::Option::None,
                }
            }
            #vis fn #as_mut(&mut self) -> ::core::option::Option<#mut_name<'_, #(#generic_args),*>> {
                match self {
                    #pattern => ::core::option::Option::Some(#mut_name { #(#bindings,)* __model: ::core::marker::PhantomData }),
                    _ => ::core::option::Option::None,
                }
            }
        });
    }
    let label_body = if data.variants.is_empty() {
        quote!(match *self {})
    } else {
        quote!(match self { #(#label_arms),* })
    };
    Ok(quote! {
        #[derive(::core::fmt::Debug, ::core::clone::Clone, ::core::marker::Copy, ::core::cmp::PartialEq, ::core::cmp::Eq, ::core::hash::Hash)]
        #vis enum #label { #(#labels),* }
        #(#generated)*
        impl #ig #name #tg #wc {
            #vis fn label(&self) -> #label { #label_body }
            #(#access)*
        }
    })
}
