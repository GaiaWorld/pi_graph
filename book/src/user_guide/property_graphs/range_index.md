# 范围索引

用实现 FieldLookup::range 的字段支持范围检索；需要按字段有序输出时再提供 FieldLookup::ordered。用 Included、Excluded、Unbounded 表达边界。And 和 Or 组合条件，ordered 明确排序方向；同键记录若需要稳定顺序，应另行约定。

```rust,noplayground
{{#include ../../../../graph-index/tests/schema_runtime.rs:guide_range}}
```

对邻接查询，应先受锚点与方向限制，再考虑属性条件。逐锚点限量发生在后端返回匹配结果之后，不承诺后端下推有序 top-k。
