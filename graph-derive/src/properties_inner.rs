//! 属性派生尚未实现；返回明确编译错误，不影响旧派生。
use super::PropertyRole;
use proc_macro2::TokenStream;
// 根导出原样传入编译器 token；不在根模块转换或选择业务角色。
pub(crate) fn node_properties(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    super::derive(input.into(), PropertyRole::Node).into()
}

pub(crate) fn edge_properties(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    super::derive(input.into(), PropertyRole::Edge).into()
}

pub(super) fn derive(_: TokenStream, _: PropertyRole) -> TokenStream {
    quote::quote! { compile_error!("NodeProperties/EdgeProperties 的设计已声明，生成实现尚未完成"); }
}
