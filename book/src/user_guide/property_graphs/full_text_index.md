# 全文检索

pi_graph 没有内置全文索引、分词、模糊匹配或相关度排名。少量数据可用字符串谓词扫描；需要词法搜索时先由外部搜索系统取得完整图 ID，再用这些 ID 作为起点。

```rust,noplayground
{{#include ../../../../graph-storage/tests/guide_intro.rs:text}}
```

异步环境可先 await 外部检索，再用 async_nodes_by_id 进入图查询。外部服务与图的版本一致性由应用管理；已删除 ID 会被跳过。
