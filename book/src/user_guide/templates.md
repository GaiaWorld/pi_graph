# 图模板与实例生成

图模板定义可重复使用的结构。一次生成从一个**主图模板版本**开始；普通节点变成实例节点，**引用位**会展开被引用的子图版本。公开端口是调用方的接线入口，可以指到本层普通节点，也可以继续指到本层引用位的公开端口。

## 图解：引用的是精确模板版本

![主图 root@3；两个引用位分别展开；两组独立节点与来源](images/templates.svg)

示例的主图有引用位 9 和 3，都指向 review@2；该模板的引用位 4 再指向 notify@1。两个 send 节点的模板身份相同，但来源路径分别为 [9, 4] 和 [3, 4]。由公开端口走到最深层后，实际连线落在实例节点的本地端口。

## 句法

下列片段省略模型、导入和错误处理；可运行写法见后面的示例。

```rust,noplayground
let definition = TemplateDefinition::new(template_id);
validate(&root_version, &catalog)?;
let instance = instantiate(&root_version, &catalog)?;
let graph = instance.graph();
let origin = instance.node_origin(instance_node_id);
```

## 参数

| 参数 | 含义 |
| --- | --- |
| root_version | 主图模板的精确版本，不按最新版本解析。 |
| catalog | 可达模板定义的只读目录；引用位目标也使用精确版本。 |
| instance_node_id | 当前实例图的节点身份；不能拿另一次实例化的 ID 来追溯。 |

## 返回值与错误

validate 返回结构校验结果，不复制模型。instantiate 成功交付 GraphInstance，业务值和端口编号按 Clone 复制；失败包含版本、引用路径及类别，不交付半张图。node_origin 返回模板版本、模板节点和引用路径。校验不替代端口图的类型、容量与重复连接校验。

## 示例

### 组装目录与公开端口
这里沿用 graph-template/tests/expansion.rs 中的 version、node、reference、local 和 public 辅助函数，分别构造精确版本、本层节点、引用位、本地端口和引用位公开端口。先定义叶模板，再让中间层和主图按精确版本引用它。
```rust,noplayground
{{#include ../../../graph-template/tests/expansion.rs:template_catalog}}
```

### 展开两次并追溯来源
```rust,noplayground
{{#include ../../../graph-template/tests/expansion.rs:template_expand}}
```

## 异步用法与边界

validate 和 instantiate 都是同步操作。实例化后可借用实例图，用 [SparseAsyncRead](getting_started.md#异步读取) 执行异步查询。

## 常见使用场景

复用工作流片段、标准化子图接线、把实例错误定位回模板编辑器。

## 最佳实践

- 发布时记录精确版本，不依赖别名指向最新版本。
- 按引用位路径区分不同展开，不能仅按模板节点编号做去重。
- 结构校验通过后，仍需按应用要求检查端口类型等规则。
