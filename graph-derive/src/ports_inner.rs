//! 显式端口声明的解析、静态校验与协议生成。

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use std::collections::HashSet;
use syn::{parse_quote, visit_mut::VisitMut, Type};
use syn::{spanned::Spanned, Attribute, Data, DeriveInput, Expr, Fields, LitInt, LitStr, Path};

struct Port {
    id: u32,
    ty: Expr,
    name: Option<LitStr>,
    array: bool,
}
struct Declaration {
    pattern: Tokens,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
}

pub(super) fn derive(input: TokenStream) -> TokenStream {
    // 解析模型与路径 -> 校验全部显式声明 -> 一次生成元数据与节点协议；失败只返回诊断。
    syn::parse::<DeriveInput>(input)
        .and_then(expand)
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

fn reject_attributes(attrs: &[Attribute]) -> syn::Result<()> {
    for attr in attrs {
        if ["input", "output", "ports", "graph"]
            .iter()
            .any(|name| attr.path().is_ident(name))
        {
            return Err(syn::Error::new_spanned(attr, "端口属性位置无效"));
        }
    }
    Ok(())
}

fn ports(attrs: &[Attribute]) -> syn::Result<(Vec<Port>, Vec<Port>)> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut input_ids = HashSet::new();
    let mut output_ids = HashSet::new();
    for attr in attrs {
        let input = attr.path().is_ident("input");
        if !input && !attr.path().is_ident("output") {
            continue;
        }
        let mut id = None;
        let mut ty = None;
        let mut name = None;
        let mut array = false;
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("id") {
                if id.is_some() {
                    return Err(meta.error("重复 id"));
                }
                let literal: LitInt = meta.value()?.parse()?;
                if !literal.suffix().is_empty() && literal.suffix() != "u32" {
                    return Err(syn::Error::new_spanned(literal, "id 必须为 u32 整数文字"));
                }
                id = Some(literal.base10_parse::<u32>()?);
            } else if meta.path.is_ident("ty") {
                if ty.is_some() {
                    return Err(meta.error("重复 ty"));
                }
                ty = Some(meta.value()?.parse::<Expr>()?);
            } else if meta.path.is_ident("name") {
                if name.is_some() {
                    return Err(meta.error("重复 name"));
                }
                name = Some(meta.value()?.parse::<LitStr>()?);
            } else if meta.path.is_ident("array") {
                if !input || array {
                    return Err(meta.error("array 仅允许在输入上声明一次"));
                }
                array = true;
            } else {
                return Err(meta.error("未知端口参数"));
            }
            Ok(())
        })?;
        let port = Port {
            id: id.ok_or_else(|| syn::Error::new_spanned(attr, "缺少 id"))?,
            ty: ty.ok_or_else(|| syn::Error::new_spanned(attr, "缺少 ty"))?,
            name,
            array,
        };
        let ids = if input {
            &mut input_ids
        } else {
            &mut output_ids
        };
        if !ids.insert(port.id) {
            return Err(syn::Error::new_spanned(attr, "同方向端口编号重复"));
        }
        if input {
            inputs.push(port);
        } else {
            outputs.push(port);
        }
    }
    Ok((inputs, outputs))
}

fn runtime_path(attrs: &[Attribute]) -> syn::Result<Path> {
    let mut explicit = None;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("graph")) {
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("core") {
                return Err(meta.error("未知 graph 参数"));
            }
            if explicit.is_some() {
                return Err(meta.error("重复 core"));
            }
            explicit = Some(meta.value()?.parse::<Path>()?);
            Ok(())
        })?;
    }
    if let Some(path) = explicit {
        return Ok(path);
    }
    match proc_macro_crate::crate_name("pi_graph_core") {
        Ok(proc_macro_crate::FoundCrate::Itself) => Ok(syn::parse_quote!(crate)),
        Ok(proc_macro_crate::FoundCrate::Name(name)) => {
            let name = if name == "pi_graph_core" {
                String::from("graph_core")
            } else {
                name
            };
            let ident = format_ident!("{}", name.replace('-', "_"));
            Ok(syn::parse_quote!(::#ident))
        }
        Err(error) => Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            error.to_string(),
        )),
    }
}

// Walk nested types, qualified associated types, generic bounds and const expressions.
struct Rebind {
    model: Type,
    error: Option<syn::Error>,
}

// Macro input is opaque: inspect identifiers only, never parse or rewrite its tokens.
fn macro_self_span(tokens: Tokens) -> Option<Span> {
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
fn expand(mut input: DeriveInput) -> syn::Result<Tokens> {
    let model_name = &input.ident;
    let (_, args, _) = input.generics.split_for_impl();
    let model = parse_quote!(#model_name #args);
    let mut rebinder = Rebind { model, error: None };
    rebinder.visit_generics_mut(&mut input.generics);
    // 与 Ext 保持同样的类型宏限制，即使业务字段不参与端口推导也拒绝不透明 Self。
    match &mut input.data {
        Data::Struct(data) => {
            for field in &mut data.fields {
                rebinder.visit_type_mut(&mut field.ty);
            }
        }
        Data::Enum(data) => {
            for variant in &mut data.variants {
                for field in &mut variant.fields {
                    rebinder.visit_type_mut(&mut field.ty);
                }
            }
        }
        Data::Union(_) => {}
    }
    if let Some(error) = rebinder.error {
        return Err(error);
    }
    let core = runtime_path(&input.attrs)?;
    let mut value_type = None;
    for attr in input
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("ports"))
    {
        attr.parse_nested_meta(|meta| {
            if !meta.path.is_ident("value_type") {
                return Err(meta.error("未知 ports 参数"));
            }
            if value_type.is_some() {
                return Err(meta.error("重复 value_type"));
            }
            value_type = Some(meta.value()?.parse::<Path>()?);
            Ok(())
        })?;
    }
    let value_type = value_type
        .ok_or_else(|| syn::Error::new(input.ident.span(), "缺少 #[ports(value_type = Type)]"))?;
    let mut declarations = Vec::new();
    match &input.data {
        Data::Struct(data) => {
            for field in &data.fields {
                reject_attributes(&field.attrs)?;
            }
            let (inputs, outputs) = ports(&input.attrs)?;
            declarations.push(Declaration {
                pattern: quote!(_),
                inputs,
                outputs,
            });
        }
        Data::Enum(data) => {
            for attr in &input.attrs {
                if attr.path().is_ident("input") || attr.path().is_ident("output") {
                    return Err(syn::Error::new_spanned(attr, "enum 端口须声明在变体上"));
                }
            }
            for variant in &data.variants {
                for field in &variant.fields {
                    reject_attributes(&field.attrs)?;
                }
                for attr in &variant.attrs {
                    if attr.path().is_ident("ports") || attr.path().is_ident("graph") {
                        return Err(syn::Error::new_spanned(attr, "公共配置须声明在类型上"));
                    }
                }
                let name = &variant.ident;
                let pattern = match &variant.fields {
                    Fields::Named(_) => quote!(Self::#name { .. }),
                    Fields::Unnamed(_) => quote!(Self::#name ( .. )),
                    Fields::Unit => quote!(Self::#name),
                };
                let (inputs, outputs) = ports(&variant.attrs)?;
                declarations.push(Declaration {
                    pattern,
                    inputs,
                    outputs,
                });
            }
        }
        Data::Union(data) => {
            return Err(syn::Error::new(
                data.union_token.span(),
                "NodePorts 不支持 union",
            ))
        }
    }
    let name = &input.ident;
    let visibility = &input.vis;
    let input_name = format_ident!("{}InputPort", name);
    let output_name = format_ident!("{}OutputPort", name);
    let mut generics = input.generics.clone();
    generics
        .make_where_clause()
        .predicates
        .push(syn::parse_quote!(#value_type: ::core::cmp::Eq));
    let (impl_generics, type_generics, where_clause) = generics.split_for_impl();
    let mut lifetime_name = String::from("__port_view");
    while input
        .generics
        .lifetimes()
        .any(|parameter| parameter.lifetime.ident == lifetime_name)
    {
        lifetime_name.push('_');
    }
    let lifetime = syn::Lifetime::new(&format!("'{lifetime_name}"), input.ident.span());
    let input_count = declarations
        .iter()
        .map(|declaration| declaration.inputs.len())
        .max()
        .unwrap_or(0);
    let output_count = declarations
        .iter()
        .map(|declaration| declaration.outputs.len())
        .max()
        .unwrap_or(0);
    let mut input_queries = Vec::new();
    let mut output_queries = Vec::new();
    let mut input_ids = Vec::new();
    let mut output_ids = Vec::new();
    for declaration in &declarations {
        let pattern = &declaration.pattern;
        let input_cases = declaration
            .inputs
            .iter()
            .map(|port| port_case(port, &input_name, &core, &value_type, true));
        let output_cases = declaration
            .outputs
            .iter()
            .map(|port| port_case(port, &output_name, &core, &value_type, false));
        input_queries.push(
            quote!(#pattern => match port { #(#input_cases,)* _ => ::core::option::Option::None }),
        );
        output_queries.push(
            quote!(#pattern => match port { #(#output_cases,)* _ => ::core::option::Option::None }),
        );
        let inputs = declaration
            .inputs
            .iter()
            .map(|port| port.id)
            .chain(::std::iter::repeat(0))
            .take(input_count);
        let outputs = declaration
            .outputs
            .iter()
            .map(|port| port.id)
            .chain(::std::iter::repeat(0))
            .take(output_count);
        let input_len = declaration.inputs.len();
        let output_len = declaration.outputs.len();
        input_ids.push(quote!(#pattern => ::core::iter::Iterator::take(::core::iter::IntoIterator::into_iter([#(#inputs),*]), #input_len)));
        output_ids.push(quote!(#pattern => ::core::iter::Iterator::take(::core::iter::IntoIterator::into_iter([#(#outputs),*]), #output_len)));
    }
    let receiver = if declarations.is_empty() {
        quote!(*self)
    } else {
        quote!(self)
    };
    Ok(quote! {
        #visibility struct #input_name<T> { value_type: T, name: ::core::option::Option<&'static str>, mode: #core::InputMode }
        #visibility struct #output_name<T> { value_type: T, name: ::core::option::Option<&'static str> }
        impl<T: ::core::cmp::Eq> #core::PortRef for #input_name<T> {
            type ValueType = T;
            fn value_type(&self) -> &T { &self.value_type }
            fn name(&self) -> ::core::option::Option<&str> { self.name }
        }
        impl<T: ::core::cmp::Eq> #core::InputPortRef for #input_name<T> {
            fn mode(&self) -> #core::InputMode { self.mode }
        }
        impl<T: ::core::cmp::Eq> #core::PortRef for #output_name<T> {
            type ValueType = T;
            fn value_type(&self) -> &T { &self.value_type }
            fn name(&self) -> ::core::option::Option<&str> { self.name }
        }
        impl #impl_generics #core::NodePorts for #name #type_generics #where_clause {
            type PortId = u32;
            type ValueType = #value_type;
            type InputRef<#lifetime> = #input_name<#value_type> where Self: #lifetime;
            type OutputRef<#lifetime> = #output_name<#value_type> where Self: #lifetime;
            type InputPorts<#lifetime> = ::core::iter::Take<::core::array::IntoIter<u32, #input_count>> where Self: #lifetime;
            type OutputPorts<#lifetime> = ::core::iter::Take<::core::array::IntoIter<u32, #output_count>> where Self: #lifetime;
            fn input_port(&self, port: u32) -> ::core::option::Option<Self::InputRef<'_>> { match #receiver { #(#input_queries,)* } }
            fn output_port(&self, port: u32) -> ::core::option::Option<Self::OutputRef<'_>> { match #receiver { #(#output_queries,)* } }
            fn input_ports(&self) -> Self::InputPorts<'_> { match #receiver { #(#input_ids,)* } }
            fn output_ports(&self) -> Self::OutputPorts<'_> { match #receiver { #(#output_ids,)* } }
        }
    })
}

fn port_case(
    port: &Port,
    name: &syn::Ident,
    core: &Path,
    value_type: &Path,
    input: bool,
) -> Tokens {
    let id = port.id;
    let ty = &port.ty;
    let label = port.name.as_ref().map_or_else(
        || quote!(::core::option::Option::None),
        |name| quote!(::core::option::Option::Some(#name)),
    );
    let mode = if port.array {
        quote!(#core::InputMode::Array)
    } else {
        quote!(#core::InputMode::Single)
    };
    let mode_field = input.then(|| quote!(mode: #mode,));
    quote!(#id => ::core::option::Option::Some(#name { value_type: const { let value: #value_type = #ty; value }, name: #label, #mode_field }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn nested_opaque_self_tokens_are_rejected_but_literals_are_not_identifiers() {
        use quote::quote;
        assert!(super::macro_self_span(quote! { outer!(inner!(Self::Value)) }).is_some());
        assert!(super::macro_self_span(quote! { "Self" }).is_none());
        assert!(super::macro_self_span(quote! { Other }).is_none());
    }

    #[test]
    fn opaque_self_is_rejected_before_generating_any_protocol() {
        let input = syn::parse_quote! {
            #[graph(core = graph_core)]
            #[ports(value_type = u8)]
            struct Model<T: Bound<identity_type!(Self)>> { value: T }
        };
        let error = super::expand(input).unwrap_err();
        assert!(error
            .to_string()
            .contains("Self in macro tokens is unsupported"));
    }
}
