# 可组合图遍历查询

实现根：graph-query；底层能力扩展涉及 graph-core，内存后端接线涉及 graph-storage。
现有入口：graph-query 的 `query(&view)`、`TraversalExt` / `AsyncTraversalExt`；后端搜索协议位于 graph-core。
验证基线：2026-11-12，在 D:/dev/pi_graph 执行 cargo check --workspace 成功；存在既有 dead_code 警告，编译成功不代表异步设计桩可执行。

## 已确认范围

### 查询模块收敛

链式门面走查：graph-api 固定版本的 walker/multi_step_example.rs（follows → created）及 detour_example.rs（每个父输入取至多一条子结果）已有 `walker_guide_chains` 同步/异步编译消费者。以显式 Person ID 集合作为起点，标签用 SparseGraph 局部谓词表达；不假设上游标签索引等价，也不执行设计桩。主链从 query、条件邻接、端点到读取式值输出及收集均可点调用；detour 子流需要 seed / async_seed 引入父输入，这是子查询起点，不是链式步骤缺口。

链式门面已补 first/fold/reduce、into_iter、probe/debug_results 及异步对应入口（异步使用已有 into_stream），均委托既有组合器；walker_terminal_methods 覆盖返回类型和 Send。扩展自由函数如存在性/flat_map、dedup/expand、可失败/await 结果转换和异构错误映射/移动，由实际用例决定是否补点调用。普通/索引写入保留 select_and_write 或异步显式两阶段。

与 graph-api 31fd688 的 Walk 源码仍有语义差异：上游 Graph::walk()/walk_mut() 是图方法；本库 query(&view) 与选取后写入分离。上游 reduce 比较两个元素访问对象，产出至多一个 ID 且可继续走图；本库 reduce 归约拥有型 Traverser 并终结。上游 fold/probe/tagged dbg/control_flow 可读取元素；本库这些门面只处理位置和上下文，属性可预读至上下文，但不会自动重读。上游 IntoIterator trait 支持 for 并直接交付 ID；本库显式 into_iter() 交付 Result<Traverser, E>。已确认不隐式整模型复制、逐父输入构造 detour 子流、两阶段写入和索引 DSL 可选。可组合选择已设计为 `select_by` / `async_select_by`（traversal_select.rs），有限输入成功耗尽后输出至多一条原项，候选优于暂定项才替换，同分保留首项；首错丢弃暂定项。`best_node_then_walk` 验证读取非 Clone 评分→选择→继续走边及异步 Send，推进仍为设计桩；不改现有终结 reduce。真正异步判定已设计为 `await_control_results`（traversal_control.rs）：借固定视图与临时位置、消费上下文，由回调按需异步读取和处理缺失；AwaitControlled 保存原位置和在途 Future，复用四种控制动作。`await_control_reads_current_node` 验证 SparseAsyncRead::node().await、非 Clone 上下文、借用外部谓词及 Send；推进仍为桩。`await_probe` 与 `await_fold` 已接入链式门面。前者只借临时位置和上下文来构造 Future，复用 AwaitControlled 的原项保持、失败终止与取消恢复；后者串行转移累积值和完整项，取消终结放弃整条查询，不保留折叠进度。两者可在回调内用固定视图异步读取，由调用方处理缺失与链级错误。`await_probe_and_fold_reads` 通过真实节点读取与借用外部条件的 Send 编译验收，工作区全目标、壳芯、差异检查通过；执行路径仍含设计桩。

逐锚点限量落在 `AdjacentEdges::limit_per_anchor` / `AsyncAdjacentEdges::limit_per_anchor`（graph-query/src/traversal_adjacent.rs），沿用现有条件搜索步骤与后端协议。限制按输入记录重置，在后端匹配后、下游过滤前生效；并非全流 take，也不保证减少后端准备期开销。同步/异步无 DSL 多跳消费者已接入并通过全目标编译及壳芯检查。推进芯尚未实现；运行验收须覆盖重复锚点分别计数、零上限不触发上游、达到上限不额外推进、下游过滤不补取及 Pending 恢复不重置配额。

无 DSL 多跳验收：`graph-storage/tests/async_read_contract.rs` 的 `target_names` / `async_target_names` 使用 SparseGraph / SparseAsyncRead，从全图节点筛选来源，按出边权重闭包执行锚点邻接，移动到目标，读取目标名称并收集到 `BTreeSet<String>`。链式读取式输出由 `TraversalExt::map_node` / `map_edge` 和 `AsyncTraversalExt::async_map_node` / `async_map_edge` 提供，内部复用已有元素访问和任意值转换，不新增推进状态。同步结果为标准可失败迭代器；异步只等待对象读取，随后同步映射，读取错误以 `map_error` 映射。`target_names` / `async_target_names` 已改用新入口，`mapped_edge_weights` 另覆盖边入口；消费者编译验证借用模型和收集 Future 的 Send，不执行已有设计桩。

已确认目标：达到 graph-api 风格的遍历体验，保留显式搜索入口、条件邻接、读取式闭包和链式组合。源码布局优先保持各 crate 的 `src/` 平铺；上一轮内部子目录仅为当前状态，不作为下一轮布局目标。

当前先收敛组织，暂缓扩张适配视图矩阵。链式 API 是文档主入口，crate 根导出保留。来源、元素访问和值输出目前位于内部 `sources/`、`elements/`、`output/`；对应旧 `traversal_*` 子模块路径已移除。三个旧搜索协议子模块路径已移除，协议由 graph-core 单源声明、graph-query 根重导出。属性 DSL 保留为可选能力；基本遍历不要求所有视图支持它。

Walker crate 边界已确认：`graph-query` 和 `graph-algo` 均正常依赖 `graph-walk`；后者只依赖 `graph-core`，拥有 `Walker` / `AsyncWalker`、`WalkerIter` 和同步/异步 BFS/DFS。`graph-query` 重导出原 Walker 路径，在 `traversal_walk.rs` 用两个异步 Walker 的 `view()` 接回 `TraversalView`。`graph-algo` 仅跨层集成测试依赖 `graph-query`。全目标编译、三个 crate 的现有测试及壳芯检查通过；异步 Walker 的设计桩未做运行验收。

普通邻接优先使用局部枚举加读取式闭包；高扇出、可下推或逐锚点有序 top-k 以真实用例验证索引价值。属性 DSL 已迁入 `graph-index`：表达式、构造扩展与多字段 schema、解释器同属索引 crate。原 `graph_query` 属性类型和扩展 trait 改从 `graph_index` 导入；开放的搜索协议仍由 `graph-core` 单源定义，`graph-query` 保留协议根重导出与链式调用。两个 crate 无相互的正常依赖；索引跨层测试仍使用 `graph-query`。全目标编译、两个 crate 的现有测试与壳芯检查通过，执行桩行为未验收。

### 2026-11-12 补充：完整查询体验对标要求（当前设计轮）

MapIds 条件搜索：用户确认先支持 IdentityIndependent 借用包装，显式保证身份重命名前后匹配及要求顺序均不变；纯属性条件通常可用，含身份约束、按外部 ID 排序或要求外部 ID 同分破序的条件不满足前提，不自动验证。map_ids.rs 新增包装及六项同步/异步搜索声明，原条件交底层保留其执行策略/错误/顺序，结果复用 TranslatedIds / AsyncTranslatedIds 翻译；邻接外部 anchor 独立反查、方向不变，反查缺失空结果且零底层搜索请求，命中须正向还原。包装与 DirectionIndependent / SelectionIndependent 为独立保证，组合按外层先解包。translated_search 用真实 PublicNode/PublicEdge、借用映射表与非 static Model 谓词验证六种入口、结果外部身份及 Send；未包装条件 compile_fail 1 passed，workspace/消费者/壳芯检查通过。新增包装与构造及六个 trait 方法，执行芯仍桩；真实索引 DSL 与组合包装消费者现已补齐：graph-index/tests/schema_contract.rs 的 translated_index_conditions / async_translated_index_conditions 由实际 eq().and().ordered() 节点条件及边 eq 条件调用，以 QueryNode / QueryEdge 外部新类型覆盖身份→边过滤→反向以及边过滤→反向→身份两种构造顺序，包装均按外层先解包。覆盖节点条件起点→Both/Incoming 邻接条件→target、边条件起点→source，异步端点 Infallible 显式映射到 SyncIndexError，完整收集 Future Send。cargo check -p pi_graph_index --test schema_contract 通过；只新增编译消费者，无库接口或执行行为变更，不证明索引计划、结果顺序或映射往返运行正确。身份敏感条件翻译及运行验收未覆盖。

MapIds 异步基础读取：map_ids.rs 新增 AsyncTranslatedIds，持稳定映射借用及 Option<R> 候选游标，取消沿用底层进度、同次 poll 翻译并校验往返，首错或耗尽释放且永久终止。新增全图节点/边、出/入边、节点存在性、节点/边对象、边端点八项异步能力声明，保留同步身份契约与底层错误。无法反查不启动后端，现存身份翻译缺失或往返违约仍 panic，不静默过滤；对象复用 TranslatedNodeRef/TranslatedEdgeRef 拥有底层 Guard。映射需 Sync、不需 Clone/static，挂起期间保存的外部请求身份及成功拥有对象中的身份需 Send，不对同步映射额外加约束。async_translated_read 以非 static Sparse 模型及泛型映射验证外部节点起点→边属性→target、全图节点/边及端点读取 Future Send；工作区/消费者/壳芯检查通过，芯未实现。具体身份域证据已由 concrete_external_read 补齐：PublicNode / PublicEdge 为不同于底层的身份类型，NodeTable / EdgeTable 借用外部身份切片且自身不 Clone，输入需覆盖全部可见身份并无重复。map_ids.rs 为 TranslatedNodeRef / TranslatedEdgeRef 声明 Project<P>，保持底层投影表示及 Guard 借用，不自动翻译投影内容中的身份，外部身份/端点从 NodeRef/EdgeRef 取得。消费者覆盖同步/异步节点投影→入边→边投影→source、直接节点对象读取与边对象外部身份/双端点类型，创建/收集及单项读取 Future Send 编译通过。新增两个 trait 方法，无新库状态；仅测试新增两类身份及借用映射表。异步邻居及新身份域条件搜索仍需补齐；取消和映射违约的运行验收未执行。

2026-11-17 X10 映射值搜索首批：用户确认先提供谓词扫描，通用映射值 DSL/排序继续保留缺口。mapped_search.rs 声明 MappedSearchError<N,E> 的 MissingNode / MissingEdge，以及 MapNodes / MapEdges 各自 NodeSearch / EdgeSearch。条件读取当前视图值，映射前模型索引不复用；同步准备阶段按身份枚举顺序逐项访问、映射及判定，收集匹配 ID 后返回 IntoIter，缺失立即类型化失败并丢弃部分结果。每候选访问/判定一次，后续属性访问重新映射，不隐含缓存；拓扑、属性、mapper 和谓词须稳定。mapped_predicate_search 用非 static Model 双映射为 String 后以借用 needle 谓词连接节点/边搜索、多跳端点与收集；工作区/消费者编译及壳芯检查通过，芯仍 todo。无新增壳结构体，新增错误枚举及四个 trait 方法。局部邻接现已在 mapped_search.rs 为两种映射视图声明 AdjacentEdgeSearch：仅打开指定方向的邻接，Both 在对象读取前按边身份合并，自环一次、平行边保留；无效或不可见锚点为空，不读取锚点模型，不跨搜索去重。沿用 MissingEdge 与同步准备阶段收集的失败边界。mapped_predicate_search 以非 static 双映射和借用条件增加三方向直接协议消费者；此消费者只验证接线，不证明实际去重、零全图扫描或映射调用次数。新增两个 trait 方法，无新增结构体。异步全图现已由 async_mapped_search.rs 声明：用户确认 AsyncMappedSearchError<C,R,I> 分类 Candidate / Read / Missing，准备只打开身份游标，逐项读取当前视图对象。AsyncMappedNodeSearch / AsyncMappedEdgeSearch 各持外部 view/query 借用、Option<R> 候选游标，以及壳侧 MappedReadStep 的 Ready / Reading{id,pending:Pin<Box<dyn Future + Send>>} / Finished；取消 next 保留同一在途读取，首次错误或耗尽释放并永久终止。两种映射视图共四项 AsyncNodeSearch / AsyncEdgeSearch，候选与读取错误可异型，不增加 static、Clone 或模型 Sync 限制。async_mapped_predicate_search 验证非 static Model、借用 suffix 的 mapper、借用 needle 的谓词与节点/边收集 Future Send；实际底层候选与读取在该消费者中均为 Infallible，异构后端端到端证据仍缺，单独构造分类错误不能替代该验证。工作区、消费者及壳芯检查通过；新增两种公开游标及私有读取状态枚举，无执行实现。异步邻接现已声明：用户确认 AdjacentCandidateError<O,I>::Outgoing/Incoming 保留方向错误，以及 Both 准备出/入两个局部游标、先出后入推进。AsyncMappedAdjacentCandidates 的 outgoing/incoming 可选游标及 Both 的 seen 身份集合在壳侧真实定义；交付给 AsyncMappedEdgeSearch 之前去重，拒绝谓词的边也保留已见身份，避免自环重读重判；终止释放游标与集合。两种映射视图各声明 AsyncAdjacentEdgeSearch，复用边扫描读取状态，不读取锚点模型、不扫描全图。Both 需要两邻接游标共存，扫描需要候选与单次对象读取共存；底层资源限制不被共享借用消除。async_mapped_adjacent_search 用 SparseAsyncRead→节点子图→双映射→三方向创建及 next，返回完整 AsyncMappedSearchError<AdjacentCandidateError<SubgraphReadError<Infallible,Infallible>,SubgraphReadError<Infallible,Infallible>>,Infallible,SparseEdgeId>，验证候选/读取真实异型、非 static 模型/借用 mapper/谓词及创建和推进 Future Send。该消费者两方向错误同型，方向异型仅由泛型声明支持，仍缺具体消费者。新增公开候选游标、方向错误及三个 trait 方法，芯仍为设计桩；工作区、消费者、壳芯检查通过。通用映射值 DSL/排序及取消/清理/调用次数运行验证仍待补，X10 未闭合。

2026-11-17 X6/X10 异步映射链式构造：adapt_ext.rs 的 GraphAdaptExt 增加 async_map_nodes / async_map_edges，分别按 AsyncNodeAccess / AsyncEdgeAccess 限定 ValueMapper 输入类型，消费 self 和 mapper 后经配对芯委托现有 MapNodes::new / MapEdges::new。不 await、不读取或求值 mapper、不增加新状态；读取时的 Send/Sync 由返回视图能力限定，不改变同步入口。async_mapped_value_projection 已改为两方法连续链式构造后接节点和边专用投影、Send 收集，非 static Model 消费者、工作区编译及壳芯检查通过。无新增壳结构体，新增两个 trait 默认方法。先前“异步视图只能用构造器”的缺口现已补接口；属性读取和投影芯仍 todo，运行验证与完整条件搜索覆盖仍缺。

2026-11-17 X10 映射结果投影：mapped.rs 为 MappedNodeRef / MappedEdgeRef 声明 Project<P>，Output 沿用拥有值 V 的投影，借用限于当前对象，不读取原模型、不重调 mapper，不提供写能力；配对芯仍 todo。mapped_value_projection / async_mapped_value_projection 以非 static 原 Model 映射为独立 ProjectedName（大小写变换）后，串联节点专用投影→边→边专用投影→Send 收集，工作区和消费者编译、壳芯检查通过。无新增库壳结构体，新增两个 trait 方法。具体消费者暴露 GraphAdaptExt::map_nodes/map_edges 仅接受同步属性能力，异步视图目前须用 MapNodes::new / MapEdges::new 组合；此链式构造缺口仍需补设计，不能以构造器消费者代替完整体验。运行映射与投影调用次数、借用/Guard 回收仍未验收，X10 未闭合。

2026-11-17 X10 数据映射异步属性：mapped.rs 为 MapNodes / MapEdges 分别声明 AsyncNodeAccess / AsyncEdgeAccess，映射侧使用现有 ValueMapper 和 MappedNodeRef / MappedEdgeRef：底层访问成功后同步映射一次，保存原身份及边当前方向端点，释放底层对象后交付拥有值；缺失/错误不求值 mapper，不缓存。另一类元素原样转发。异步映射输出及所持身份要求 Send，F:Sync，不要求模型 Clone/static。mapped_async_properties 以非 static Model、借用 suffix 的 mapper 覆盖映射节点/边及未映射侧读取，拥有映射对象的权重借用跨 await 和 Send 收集；工作区/消费者编译、壳芯检查通过。无新增壳结构体，新增四个 trait 方法，芯仍 todo；映射后 Project 转发、条件搜索和运行 mapper 次数/Guard 释放仍缺，X10 未闭合，矩阵已更新。

2026-11-17 X10 数据映射异步拓扑：mapped.rs 为 MapNodes / MapEdges 分别声明 AsyncNodeIds / AsyncEdgeIds / AsyncOutEdges / AsyncInEdges / AsyncNodePresence / AsyncEdgeEndpoints，关联游标和错误原样保留，身份、方向、可见性与顺序不变，不执行 mapper 或读取权重，不增加 Clone/static 或身份 Send 约束；F:Sync 由共享异步视图要求引入。配对芯仍 todo，实际实现应同步取得底层 Send Future 后返回，不额外跨 await 保存身份。mapped_async_topology 以具体非 static Model 数据映射覆盖节点 ID/边 ID/全节点/全边及入出边与端点的 Send 收集；工作区/消费者编译、壳芯检查通过。无新增壳结构体，新增十二项 trait 方法。异步属性映射、映射后条件搜索及其运行调用次数仍缺，X10 未闭合，矩阵已更新。

2026-11-17 X10 异步组合消费者：async_subgraph_index_errors 补 Reversed<Subgraph<IndexedAsyncRead>> 和 Subgraph<Reversed<IndexedAsyncRead>> 两种组合，DirectionIndependent / SelectionIndependent 按外层视图先解包的顺序构造；邻接错误仍显式统一 Candidate(SyncIndexError) / Endpoints(Infallible)，随后接反向或过滤端点并 Send 收集。async_reversed_property_dsl 新增 selected 输入，将实际 eq().and().ordered() 与 eq() 条件同时传入该子图消费者，不以泛型签名替代 DSL 类型构造。schema_contract 编译通过，无新增库壳结构体或公开接口，芯未变。本轮自查确认取消所需状态在候选游标及 SubgraphEdgeStep 中声明、首错清理契约已写；尚未运行验证取消恢复、最新 waker、端点调用次数、Drop/Guard 回收、隐藏锚点零请求及索引错误分类。X10 不因组合编译通过而闭合。

2026-11-17 X10 子图异步单边读取：async_subgraph.rs 增加 AsyncEdgeEndpoints::endpoints 和 AsyncEdgeAccess::edge；同步阶段先判定边选择，拒绝不启动底层读取；通过后取得端点/对象，双端点节点选择通过才交付，隐藏或缺失为 None。边对象自带端点，因此无需第二次端点读取，保留底层 Project/Guard 及访问错误类型；不额外引入 SubgraphReadError。配对芯仍 todo。subgraph_async_edge_reads 覆盖非 static 模型全边→边属性回调→目标及边 ID→源端点；async_subgraph_index_errors 覆盖真实索引搜索 Candidate(SyncIndexError) / Endpoints(Infallible) 显式统一成 SyncIndexError，再连接边对象及端点读取，保持一致性错误不被吞掉。工作区、storage/index 两份消费者编译、壳芯检查通过；无新增壳结构体，新增两项 trait 方法。运行隐藏项不读取、取消/Drop 和异构失败路径尚缺，X10 未闭合，矩阵已更新。

2026-11-17 X10 子图异步边游标：用户确认局部类型化合并错误。subgraph.rs 声明 SubgraphReadError<C,R> 的 Candidate / Endpoints，AsyncSubgraphEdges 持有子图借用、候选游标及 SubgraphEdgeStep（Ready / Checking 原边与唯一端点 Future / Finished）。候选通过边选择后先保存端点操作再 await，端点 None 或任一端点隐藏跳过，错误分类保留并首错清理终止；取消恢复同一次读取。新增 Subgraph 的 AsyncEdgeIds / AsyncOutEdges / AsyncInEdges / AsyncEdgeSearch / AsyncAdjacentEdgeSearch 声明，搜索仍需 SelectionIndependent，隐藏锚点不启动底层候选。subgraph_async_edges 具体消费者覆盖全边、条件边、节点条件→显式错误统一→Both 条件邻接及 Send 计数。工作区/消费者编译、壳芯检查通过，芯仍 todo，运行取消与错误分类尚未验证。异步端点和边对象读取、异构索引错误消费者仍缺，X10 未闭合。

2026-11-17 X10 子图异步节点：async_subgraph.rs 声明 AsyncSubgraphNodes（持有 Option<R> 游标和节点选择借用），并为 Subgraph/NodeFiltered 声明 AsyncNodeIds / AsyncNodePresence / AsyncNodeAccess / AsyncNodeSearch<SelectionIndependent>。节点选择拒绝时不启动底层单项读取，通过再读取；枚举及搜索游标保持底层顺序、身份唯一性，判定及交付同次 poll 完成，取消由底层游标保留进度。首错释放游标后永久耗尽，不求值边选择，不要求模型 Clone/static。subgraph_async_nodes 覆盖非 static 模型节点 ID→数据回调、全节点及选择无关节点条件搜索的 Send 收集；工作区/消费者编译、壳芯检查通过，芯仍 todo。异步边侧将同时遇到候选游标错误和端点读取错误，错误合并或显式映射边界尚需确认，不以嵌套字符串或忽略错误接线；X10 未闭合。

2026-11-17 X10 EdgeFiltered 异步读取：view.rs 新增 AsyncNodeIds / AsyncEdgeIds / AsyncOutEdges / AsyncInEdges / AsyncNodePresence / AsyncEdgeEndpoints / AsyncNodeAccess / AsyncEdgeAccess 八项实现声明。节点枚举、存在性和读取保持源图节点集合，不调用边谓词；边枚举和邻接复用 AsyncFilteredEdges；端点和边对象先在同步阶段判定选择，拒绝直接 None 且不启动底层读取，通过则沿用底层访问与错误，不改变端点方向，不额外跨 await 捕获身份。关联访问对象保留底层 Project 能力及 Guard 所有权，芯仍明确 todo。edge_filtered_async_reads 覆盖非 static 模型四类起点、节点/边回调、入出边和端点；edge_filtered_search_to_endpoint 覆盖选择无关条件搜索→Both 邻接→边数据→目标→Send 收集。工作区/消费者编译、壳芯检查通过。无新增壳结构体，新增八个 trait 方法；矩阵已更新。运行隐藏边不发起读取、错误/取消、对象释放和子图异步能力仍待验证/补齐，X10 未闭合。

2026-11-17 X10 异步边过滤搜索：async_filtered_search.rs 声明 AsyncFilteredEdges（Option<R> 持有唯一游标，借稳定谓词），以及 EdgeFiltered 对 SelectionIndependent 条件的 AsyncNodeSearch / AsyncEdgeSearch / AsyncAdjacentEdgeSearch。节点搜索保留原游标，边及邻接用新游标同步判定可见性，保持底层顺序和身份唯一性；只有底层 next 可挂起，已读取身份的判定和交付同次 poll 完成，取消进度留在持有游标中。首错/耗尽释放游标，不预取或重启；准备操作由查询组合器保存。芯仍 todo。async_edge_filtered_search 覆盖外部阈值借用、三类搜索、Both 邻接及过滤后反向双包装，Send 计数消费者、工作区编译和壳芯检查通过；未接端点链，因为 EdgeFiltered 异步拓扑/属性协议尚缺。子图异步端点可见性读取状态、真实索引异步消费者及运行取消验证仍待补，X10 未闭合。

2026-11-17 X10 过滤索引消费者补充：schema_contract 新增 filtered_index_conditions，真实多字段索引图经节点过滤、边过滤及边过滤后反向，分别连接条件节点/边搜索、Both/Incoming/Outgoing 邻接与端点。consume 实际构造 eq().and().ordered() 节点条件及 eq() 边条件后调用，不以任意泛型替代 DSL 构造；查询结果保持完整 Result 后继续受控修改，检查类型层借用释放。组合视图明确同时需要选择无关和方向无关保证。filtered_search 文档新增 EdgeFiltered 和 Subgraph 未包装条件的编译拒绝用例，实际 2 项通过；索引消费者编译、壳芯检查通过。无新增库壳结构体或接口，芯未变；不证明运行可见性、索引计划、排序或调用次数，异步过滤搜索仍待补，X10 未闭合。

2026-11-17 X10 过滤搜索首批：用户确认 SelectionIndependent 显式借用包装，保证视图查询等价于底层结果与可见身份取交集；方向无关不蕴含选择无关。纯属性比较及不截断排序适用，拓扑度数、可达性、聚合或全局 top-k 通常不适用。filtered_search.rs 声明包装/new，并为 EdgeFiltered、Subgraph（含 NodeFiltered）声明 NodeSearch / EdgeSearch / AdjacentEdgeSearch，保留底层错误和相对顺序。边过滤复用 FilterEdges，子图复用 SubgraphNodes/SubgraphEdges；隐藏子图锚点不启动底层搜索，边候选需边选择与双端点可见，端点缺失沿用现有迭代器跳过语义。芯仍 todo，不能据此声称功能可运行。filtered_condition_queries 覆盖两个过滤视图三类搜索及 Reversed<Filtered> / Filtered<Reversed> 两种组合，包装顺序随视图外层逐层解包；外部阈值借用消费者、工作区编译及壳芯检查通过。异步过滤搜索及可见性检查状态、真实索引消费者、未包装条件拒绝用例仍缺，X10 未闭合。

2026-11-17 X10 具体属性 DSL 验证：schema_contract 的同步 consume 构造 eq().and().ordered() 节点条件和 eq() 边条件，交给 reversed_index_conditions，保留完整 Result 后继续受控属性修改及删除，用于检查读借用释放；async_reversed_property_dsl 显式构造同类 DSL 并接异步反向索引查询。未以任意 NQ/EQ 替代 DSL 类型构造；不要求模型 Clone/static，异步字段及值按共享条件要求 Sync。无新增库壳结构或公开接口，芯未变；这仍只是类型接线，尚不证明索引执行计划、排序稳定性或方向转换的运行正确性。

2026-11-17 X10 反向索引搜索验证：schema_contract 新增 reversed_index_conditions / async_reversed_index_conditions，真实 IndexedGraph<SparseGraph,NodeIndexes,EdgeIndexes> 条件经 DirectionIndependent 包装后连接节点搜索→方向邻接→端点及独立边搜索→源端点；泛型 NQ/EQ 须由调用方保证方向无关，不要求模型 Clone/static，异步显式检查 Send 并将 Infallible 端点错误映射为 SyncIndexError。graph-index 增加仅测试用 graph-adaptor 开发依赖，生产依赖不变。reversed_search 模块 compile_fail 验证未包装条件不能直接传入反向节点搜索，实际运行 1 项通过。工作区/索引消费者编译、壳芯检查和 diff 检查通过。无新增库壳结构体或公开接口；这些仅验证真实索引包装上的协议接线，尚不证明具体属性 DSL、索引计划复用或运行方向，X10 未闭合。

2026-11-16 X10 反向搜索：用户确认显式借用包装方案。reversed_search.rs 声明 DirectionIndependent<'q,Q> / new，调用方保证条件不依赖反向改变的源目标、端口或方向含义；不自动验证、不复制或分配条件。Reversed 为包装实现 NodeSearch / EdgeSearch / AdjacentEdgeSearch 及对应三种异步协议，复用底层游标、错误和条件；邻接 Outgoing/Incoming 互换，Both 保持，顺序沿用底层，不改写 Q。六项执行芯及包装构造仍为 todo。borrowed.rs 补 &G 三种同步搜索显式转发，使借用图反向视图具备所需底层能力。reversed_condition_search / async_reversed_condition_search 具体消费者覆盖外部阈值捕获、节点及边条件起点、方向条件邻接、端点及 Send 收集；工作区/消费者编译、壳芯检查通过。无运行方向/索引复用证据；索引具体包装消费者和拒绝未包装条件用例尚待补，X10 未闭合，矩阵已更新。

2026-11-16 X10 搜索协议归属调整：用户确认将后端搜索能力下沉 graph-core，保持 graph-adaptor 只依赖核心协议。原 graph-query/src/query.rs、async_query.rs、adjacent_search.rs 的定义机械迁移至 graph-core 同名模块，涉及 NodeSearch / EdgeSearch / AsyncNodeSearch / AsyncEdgeSearch / AdjacentEdgeSearch / AsyncAdjacentEdgeSearch 及 EdgeDirection，签名和语义未改；graph-query 原模块及根重导出保持可用，graph-core 同时提供模块和根路径。无新增壳结构体或执行接口，仅上述 trait/enum 的定义归属迁移；不新增 crate 依赖。工作区及 storage/index 两份消费者编译、壳芯检查通过。反向视图的搜索实现尚未新增：任意 Q 可能编码方向、端口或锚点，不能只翻转 EdgeDirection 就无条件透传整个 Q；需先界定可安全复用的方向无关条件或显式转换入口，再声明实现，X10 未闭合。

2026-11-16 X10 反向边投影：view.rs 为 ReversedEdgeRef<R> 声明 Project<P>::project，Output 复用底层 R 的关联投影，借用不超过本次包装对象/Guard；不复制、不重读图、不提供可写能力。投影表示沿用底层，不重写其中潜在方向字段；反向端点只由 EdgeRef::source/target 提供。配对芯仍 todo，P 置于方法泛型避免 inherent impl 未约束类型参数。reversed_edge_projection / reversed_async_edge_projection 消费者覆盖非 static 模型边 ID→专用边投影→String 值流→集合，异步 Send 收集通过；工作区/消费者编译、壳芯检查通过。无新增壳结构体，新增一个 trait 方法。X10 条件搜索及其他视图异步能力仍缺，运行投影与 Guard 生命周期行为及独立轻审尚未验收。

2026-11-16 X10 反向异步属性：view.rs 为 Reversed 声明 AsyncNodeAccess::node / AsyncEdgeAccess::edge。节点访问对象及错误沿用底层，边访问对象复用 ReversedEdgeRef 包装底层 Send 对象，保留身份和权重并交换端点；不复制或延长 Guard，不增加身份 Send/static 约束，不要求同步访问能力。配对芯在同步阶段接受身份、实际实现应先取得底层 Send Future 再等待；当前仍为明确 todo。reversed_async_properties 消费者覆盖非 static 模型节点读取→反向出边→拥有反向边对象的 await 回调，边权重借用跨 await，读取端点并输出拥有型数据，Send 收集编译通过。工作区/消费者编译、壳芯检查通过，无新增壳结构体，新增两个 trait 方法。条件搜索及邻接搜索、Project 对反向边包装的能力转发仍待核对，X10 未闭合；本轮不证明运行端点方向或 Guard 回收。

2026-11-16 X10 反向异步拓扑：view.rs 为 Reversed 逐能力声明 AsyncNodeIds / AsyncEdgeIds / AsyncNodePresence / AsyncOutEdges / AsyncInEdges / AsyncEdgeEndpoints，节点和全图身份不变，入出边互换，端点交换；复用对应底层游标及错误，不读属性，不增加全能力约束。端点实现当前要求 NodeId: Send，身份参数在同步调用阶段交给底层 Send Future，避免 async fn 捕获非 Send 身份而无谓扩大 NodeId/EdgeId 约束；配对芯仍明确 todo。reversed_async_topology 消费者覆盖非 static SparseAsyncRead 反向后的节点 ID、边 ID、全节点、全边四类起点和双方向端点链，工作区和消费者编译、壳芯检查通过。无新增壳结构体，新增六个 trait 方法；矩阵同步更新。异步属性访问、条件搜索及其他视图异步能力仍待补，运行方向/取消行为及独立轻审未验收。

2026-11-16 X10 NodePresence 其余视图：mapped.rs 为 MapNodes / MapEdges 声明 contains_node，节点集合沿用源图，不调用 mapper；map_ids.rs 为 MapIds 声明外部节点检查，无反查或源节点不存在为 false，存在时正向往返必须还原外部身份，否则按既有映射违约 panic。无新增壳结构体，其余三个视图新增 trait 方法，执行芯仍 todo。remaining_adapted_node_ids 覆盖具体非 static Model 数据映射和泛型外部身份映射→节点 ID→边→目标；工作区/消费者编译、壳芯检查通过。矩阵的同步 NodePresence 缺口已补声明；异步及条件查询能力仍缺，X10 未闭合，未进行独立轻审或运行行为验收。

2026-11-16 X10 NodePresence 首批：graph-core/src/identity.rs 为 &G 显式保留 NodePresence；view.rs 为 Reversed / EdgeFiltered 声明 contains_node，不改变源图节点集合，边过滤不调用边谓词；subgraph.rs 为 Subgraph（包括 NodeFiltered 别名）声明 contains_node，节点选择通过且源图存在才为 true，不把选择当成存在性，不读取属性或边选择。三类视图执行芯仍为明确 todo，引用仅作协议委托。adapted_node_ids 消费者覆盖非 static 模型三种视图的节点 ID→边→目标，以及节点过滤后再反向的组合；工作区/消费者编译、壳芯检查通过。矩阵同步更新；MapNodes/MapEdges、MapIds 的 NodePresence 及适配视图异步/搜索协议仍缺，X10 未闭合。

#### X10 当前后端/视图声明矩阵（2026-11-16 核对）

表内“有”仅表示所需能力已声明，且附条件满足，不表示 todo 芯已完成；“缺”表示当前未覆盖，不能以源图支持代替视图支持；是否纳入当前范围按实际用例决定。

| 视图 | 同步全图/边 ID 起点 | 节点 ID 起点 | 条件搜索/条件邻接 | 异步起点及读取 |
| --- | --- | --- | --- | --- |
| SparseGraph / SparseAsyncRead | 有 | 有 | 有，谓词后端 | SparseAsyncRead 有 |
| IndexedGraph / IndexedAsyncRead（Sparse 多字段） | 有 | 有 | 有，搜索检查 Ready；全图及 ID 不依赖 Ready | IndexedAsyncRead 有 |
| Reversed | 有，端点按视图反转 | 有，按源图存在性及本视图可见性 | 有，须显式 DirectionIndependent 包装 | 有拓扑、属性及显式包装条件搜索声明 |
| EdgeFiltered | 有，边谓词限定可见性 | 有，按源图存在性及本视图可见性 | 有同步/异步搜索声明，须 SelectionIndependent | 有条件搜索、拓扑及属性读取声明 |
| Subgraph / NodeFiltered | 有，可见边须双端点可见 | 有，按源图存在性及本视图可见性 | 有同步/异步节点、边、邻接搜索，须 SelectionIndependent | 有节点读取、边游标、端点和边对象声明 |
| MapNodes / MapEdges | 有，数据访问按映射类型 | 有，遵循本视图身份域 | 有同步/异步全图及局部邻接谓词扫描声明；通用映射值 DSL/排序仍缺 | 有六项拓扑及节点/边属性读取声明 |
| MapIds | 有，身份经双向映射 | 有，遵循本视图身份域 | 有 IdentityIndependent 包装的三类搜索声明；身份敏感条件翻译仍缺 | 有八项基础读取、Project 及三类受限搜索声明 |

源码依据为 graph-adaptor/src/view.rs、subgraph.rs、mapped.rs、map_ids.rs 的能力 impl；NodeFiltered 是 Subgraph 类型别名。不得直接把底层搜索结果当作过滤/重映射视图的结果。异步能力以各行声明为准；NodePresence 已为表内所有同步适配视图补声明，具体运行行为仍待实现验收；后续新增必须考虑可见性、方向、身份翻译和回调借用，不能用无条件 blanket 转发填表。

adapted_identity_sources 具体消费者覆盖 Reversed、NodeFiltered 和 EdgeFiltered 的全图/边 ID 起点、移动端点、非 static 模型及收集，cargo check 通过；这是类型可组合证据，不验证运行过滤和反向。其余适配视图暂只有声明核对，未提供本轮具体消费者。无新增库壳结构/接口。X10 尚未闭合；图实例便利入口也仍待核对，不能将表内缺项当作最终排除范围。

2026-11-16 X1/X10 索引全图枚举补充：indexed_read.rs 为 IndexedGraph<G,N,E> 声明 NodeIds / EdgeIds 转发，保留源图关联迭代类型；indexed_async_read.rs 为具体 Sparse 多字段索引读取包装声明 AsyncNodeIds / AsyncEdgeIds，复用 IndexedSearchCursor 包装源图身份枚举，Error=Infallible，不新增静态或 Clone 要求。全图枚举属于拓扑读取，不检查索引 Ready，Invalid 仍可枚举；条件搜索依然必须 Ready。执行芯均为 todo，不提供源图可写旁路。indexed_identity_sources / indexed_async_identity_sources 覆盖真实索引图全节点→边→目标、全边→源、边 ID→目标及 Send 收集；工作区和 schema_contract 编译、壳芯检查通过。无新增壳结构体或独立公开函数，新增的是四个 trait 实现的 node_ids / edge_ids 方法。X1/X10 仍需适配视图覆盖矩阵、图实例便利形式及完整入口自查，运行行为与独立轻审尚缺。

2026-11-16 X1 异步全图增量：graph-core/src/async_ids.rs 声明 AsyncNodeIds / AsyncEdgeIds，以异步创建及 AsyncCursor 逐项交付身份，每可见身份一次，节点包含孤立节点，平行边保持不同身份，后端决定顺序；创建与推进错误同型，不隐含属性快照。sources/async_all.rs 声明 AsyncAllNodes / AsyncAllEdges 及 async_all_nodes / async_all_edges，接入 QueryBuilder；AllStep 保存 New / Opening（唯一创建 Future）/ Reading（取消安全游标）/ Finished，首错包装 Execution 并终止，不重查身份。SparseAsyncRead 实现两协议，复用 SparseAsyncMatches 包装源图身份迭代器，不物化全图、不读取权重。async_all_builder 以非 static 模型覆盖全节点→出边→目标、全边→源端点及 Send 收集；工作区/消费者编译、壳芯检查通过。新执行芯仍为 todo；索引同步全图转发和异步协议接线、适配视图支持矩阵、图实例便利入口核对及运行行为证据仍缺，X1 未闭合。

2026-11-16 X1 边 ID 起点：用户确认复用 EdgeEndpoints / AsyncEdgeEndpoints 检查边可见存在性，不新增独立 EdgePresence 协议。sources/edge_source.rs 声明 EdgesById / AsyncEdgesById、edges_by_id / async_edges_by_id，并接入 QueryBuilder。输入顺序及重复保留，缺失跳过；端点仅作检查，不缓存，后续 source/target 仍从同一视图读取。异步 EdgeSourceStep 为 Ready / Checking（原边身份和唯一端点 Future）/ Finished，取消 next 保存同一次读取，首错报告 Execution 后永久耗尽；构造不读取。edge_id_builder / async_edge_id_builder 覆盖非 static 模型边 ID→目标或源端点→收集及 Send Future，工作区/消费者编译、壳芯检查通过。执行芯仍为 todo，缺失/重复/错误/取消行为待运行测试。X1 剩余异步全图枚举协议、后端与索引消费者和图实例调用形式对标，未闭合。

2026-11-16 X1 同步全图起点增量：sources/all.rs 声明 AllNodes / AllEdges 及 all_nodes / all_edges，接入 QueryBuilder。仅依赖 NodeIds / EdgeIds；构造不打开枚举，首次 next 才创建借原视图的枚举；每身份一次，节点包含孤立节点，边保留不同身份平行边，顺序由后端决定。后端已保证可见性，不重新检查存在性、不读属性；耗尽释放枚举且不再打开。all_identity_builder 验证非 static 模型全节点→出边→目标和全边→源端点→收集；all_nodes_minimal / all_edges_minimal 验证仅枚举能力即可计数。工作区及消费者编译、壳芯检查通过，芯仍为 todo。异步全图枚举尚无对应协议，边 ID 起点的存在性检查能力尚待决定与接线；X1 未闭合。

2026-11-16 X1 消费者补充：builder_node_condition / async_builder_node_condition 覆盖 Sparse 节点条件搜索及外部阈值借用；presence_only_builder 仅约束 NodePresence，证实 ID 入口不强制搜索、属性或边能力。schema_contract 的 indexed_adjacent / indexed_async_adjacent 改由临时 query builder 构造节点条件查询，保留真实多字段索引→Both 条件边→端点→收集链；consume 通过 builder 对节点和边条件计数后继续 set/remove，验证终结不残留类型层读借用。两份消费者 cargo check 通过。无新增库壳结构或公开接口，芯未实现；X1 仍缺边 ID、全图起点及图实例入口覆盖决定，不以消费者通过宣称体验完整。

2026-11-16 X1 图级入口首批：query_builder.rs 声明 QueryBuilder 与 query(&view)，只借同一外部视图，不拥有图、不引入写能力或执行状态。六个方法 nodes_by_id / async_nodes_by_id / nodes_by_query / async_nodes_by_query / edges_by_query / async_edges_by_query 按方法限定所需能力，通过配对芯委托现有公开源；派生查询借原视图而非 builder，临时 builder 可先释放。builder_contract / async_builder_contract 覆盖临时入口的 ID→边展开→收集、借外部阈值的条件边搜索和 Send 收集；工作区/消费者编译、修正六个方法的壳芯委托后 lint 通过。query 构造芯仍为 todo，不宣称查询功能可运行。X1 还需节点条件及索引后端消费者、图实例方法便利形式是否需要的对标核对；边 ID/全图源目前无对应源协议，不能以 builder 已有六方法宣称完整对标闭合。

2026-11-16 X5 非 Unpin 验证补充：async_read_contract.rs 新增仅测试侧 NonUnpinQuery<T>（PhantomPinned）和 non_unpin_stream_contract，将实际非 static Sparse 查询包装后分别接 traversal_stream，以及 await_values→await_values_stream。两路均以 Pin::new(&mut stream) 通过标准 poll_next 和 Send 等待的具体编译检查，无需输入查询 Unpin，也未为 async move Future 增加 Unpin/static。该包装仅用于类型消费者，不在库新增公开壳结构或接口，不证明芯内拥有型推进已实现。此项补齐先前非 Unpin 输入的类型覆盖；运行推进、取消、唤醒和资源回收仍待实现验收，X5 独立轻审尚未进行。下一设计议题为 X1 图级 builder，需核对现有搜索/ID 入口和能力限定，避免 builder 隐含写能力或同时强制所有后端能力。

2026-11-16 X5 Stream 验证补充：mapped_standard_stream_contract 为 values_stream / try_values_stream 增加具体标准 poll_next 消费者，输出 (SparseNodeId, &str)，覆盖非 static 模型、外部借用与 Send 等待；连同既有完整项及 await 值消费者，四类桥接均有具体编译落点。traversal_stream 模块新增 compile_fail：外部会话借用不能被桥接为 static 输出；诊断实际为 lifetime may not live long enough，不绑定不存在的 E0521 编号。

X5 自查边界：声明已覆盖同步 Iterator、任意值/可失败/await 映射、完整项及业务值泛型收集、四类标准 Stream；当前消费者验证类型接线，不运行 todo 芯。尚待实现验收包含 Pending 后继续同一业务、回调次数、无预取、最新 waker 注册、首错释放、Drop 释放、部分集合丢弃，以及非 Unpin 查询推进。独立轻审及运行行为证据尚缺，本轮不认定 X5 完成。

2026-11-16 X5 标准 Stream 增量：用户确认新增 futures-core 0.3（default-features=false），graph-query 正式依赖、graph-storage 仅开发依赖。traversal_stream.rs 声明 QueryStream、StreamStep 和 Advance：Ready 持有查询，Polling 的固定地址 Future 拥有查询并返回查询及单次结果，Finished 永久结束；不保存借用自身的 Future。QueryStream 实现标准 Stream，成功归还查询后同次 poll 交付，Pending 保存同一操作及其唤醒注册，首错释放查询并报告一次，不预取下一结果。提供 traversal_stream / values_stream / try_values_stream / await_values_stream，完整查询另接入 AsyncTraversalExt::into_stream；支持非 static、非 Unpin 查询及业务 Future。QueryStream 的 Unpin 仅表示自身状态可移动，在途 Future 仍由 Pin<Box<...>> 固定。

standard_stream_contract 非执行消费者通过 poll_fn 实际类型检查完整查询 Stream 和 await 值 Stream 的 poll_next、非 static 外部 suffix 输出及 Send 等待。工作区、消费者编译及壳芯检查通过；这不证明在途 Future 构造、唤醒、取消或 Drop 行为，配对芯仍为 todo。X5 已有主要声明入口，但普通/可失败值流的具体 Stream 消费者、生命周期拒绝证据和完整自查/独立轻审仍需补齐，不能宣称闭合。

2026-11-16 X5 await 值映射增量：output/await_values.rs 声明 AwaitValues 和 await_values，接入 AsyncTraversalExt。回调消费完整项并返回拥有输入的 Send Future，Future 可借外部会话但不借构造器自身；输出 Result<V,T::Error> 与上游同型。ValueStep 壳侧声明 Ready / Applying(Pin<Box<U>>) / Finished，先保存业务操作再轮询，取消 next 恢复同一次 Future，不重复构造回调、不提前拉下一输入。成功同次 poll 交付，首错或耗尽清理后永久结束；Drop 释放本地操作，不承诺撤销远端副作用。collect_into_async 取消放弃整个流及部分集合。await_business_values 消费者覆盖非 static 模型投影、拥有上下文跨 await、外部 suffix 捕获及 Send 的 Vec<String> 收集；工作区及消费者编译、壳芯检查通过。芯仍为 todo，取消/Drop/调用次数尚无运行证据；标准 Stream 接线仍待解决，X5 未闭合。

2026-11-16 X5 可失败值映射增量：output/try_values.rs 声明 TryValues / AsyncTryValues 和 try_values / async_try_values，接入同步异步扩展 trait。映射器同步消费完整结果，返回 Result<V,T::Error>，上游及回调错误同型、不自动嵌套或字符串化；任一首错报告一次后永久耗尽。同步实现标准 Iterator，异步 next 仅上游可 Pending，回调及交付同次 poll 完成；异步 collect_into_async 取消放弃整个值流及部分集合。fallible_values / async_fallible_values 编译消费者覆盖非 static 模型与外部 suffix 捕获、投影后业务值映射、同步标准收集及异步 Send 收集；工作区和消费者编译、壳芯检查通过。芯仍为 todo；消费者错误分支仅为类型接线，不是业务错误分类或运行行为证明。标准 Stream 依赖和持有轮询操作的状态、await 值映射仍待设计，X5 未闭合。

2026-11-16 X5 任意值输出增量：output/values.rs 声明 Values / AsyncValues 及 values / async_values，接入同步异步扩展 trait。map 同步消费完整 Traverser 产生任意 V，映射后退出图移动协议，保留顺序、重复及原错误，不隐式 Clone；可先投影至上下文再 values(|item| item.context)。Values 实现标准 Iterator<Item=Result<V,E>>，可标准 collect::<Result<B,_>>()；AsyncValues::next 返回 Result<Option<V>,E>，仅上游挂起，映射后同次 poll 交付，不在被取消 Future 暂存结果；collect_into_async 逐值扩展集合，取消终结放弃整个流及部分集合。Rust 2021 固有 next 已显式捕获借用生命周期，未增加 static。

projected_business_values / async_projected_business_values 从非 static 模型专用投影得到 String，再直接收集 VecDeque<String>，工作区及消费者编译、壳芯检查通过；芯仍为 todo。AsyncValues 目前是 next 风格值流，不等同标准 Stream；标准 Stream 接线、可失败/await 值映射及运行取消/首错验证仍待闭合，X5 未完成。

2026-11-16 X5 泛型收集增量：traversal_terminal.rs 增加 collect_into / collect_into_async，分别接入 TraversalExt / AsyncTraversalExt。以 B: Default + Extend<Traverser<Position,Context>> 逐条扩展，异步 B 另需 Send，不中转完整 Vec，不要求结果 Clone。集合自身决定排序/去重；查询首错释放部分集合并返回原错误，空查询返回默认集合。异步终结 Future 拥有查询及集合，取消放弃本次操作，不承诺恢复。collect_projection_queue / async_collect_projection_queue 将非 static 模型的专用投影查询收集到 VecDeque；工作区、消费者编译及壳芯检查通过。无新增壳结构体，执行芯仍为 todo；这只闭合完整查询项的泛型集合声明，任意值映射及标准 Stream 接口仍待设计，X5 未闭合。

2026-11-16 X3 专用投影增量：elements/project.rs 声明 NodeProjectContext / EdgeProjectContext / AsyncNodeProjectContext / AsyncEdgeProjectContext 和 project_node_context / project_edge_context / async_project_node_context / async_project_edge_context，接入对应扩展 trait。投影不匹配跳过且不调用回调；匹配后回调消费限时 ProjectionRef 句柄与旧上下文，get 获取临时投影并转换为独立上下文，原位置保持。ProjectionRef 仅借当前访问对象，get 不延长 Guard；输出不能借句柄或访问对象。步骤先探测匹配，释放探测投影后调用回调；get 再次投影仍返回 Option，不假设内部可变模型永久匹配。读取缺失仍为一致性错误，首错终止；异步保存同一读取 Future，业务回调同步。

直接约束 for<'r> FnMut(Project::Output<'r>, ...) 在真实消费者上产生隐式 static 要求，已改成高阶 ProjectionRef 参数以保留非 static 模型。dedicated_projection / async_dedicated_projection 覆盖节点→投影→边→投影→收集，修正后工作区及消费者编译、壳芯检查通过；有设计桩未读字段告警。芯仍为 todo，重复投影次数与资源释放须在实现测试中验证；任意值映射及泛型收集仍待 X5，X3 尚未最终闭合或独立轻审。

2026-11-13 X3 直接过滤增量：elements/read_filter.rs 声明 NodeReadFilter / EdgeReadFilter / AsyncNodeReadFilter / AsyncEdgeReadFilter，以及 filter_node / filter_edge / async_filter_node / async_filter_edge，并接入对应扩展 trait。谓词借元素及原上下文，true 保留原项，false 只过滤不剪枝，重复逐条判定，不要求上下文 Clone；缺失报告一致性错误，读取/谓词首错后永久耗尽。异步复用壳侧 ReadStep 保存输入与读取 Future，取消 next 不重复读取，谓词仍同步。fluent_element_filter / async_fluent_element_filter 具体消费者覆盖非 static 模型及谓词外部借用、节点过滤→边展开→边过滤→Send 收集，工作区/消费者编译及壳芯检查通过。芯仍为明确 todo；专用投影、任意值映射及相应运行证据仍缺，X3 未闭合。

2026-11-13 X3 await 增量：elements/await_read.rs 声明 AwaitNodeContext / AwaitEdgeContext 及 await_node_context / await_edge_context，并接入 AsyncTraversalExt。回调消费访问对象和上下文，返回拥有输入的 Send Future，可借外部会话而不要求 static；返回 Some 新上下文保持原位置，None 过滤，Err 为 Execution。读取失败显式映射，缺失仍 MissingNode / MissingEdge。内部 AwaitReadStep 为 Ready → Reading（完整输入和读取 Future）→ Applying（原位置和业务 Future）→ Ready/Finished，取消 next 后恢复同一操作，业务完成前不读取下一输入；首错/耗尽清理后永久结束，不保证副作用回滚。访问对象可在 async move 中被拥有并在内部借用 Project 跨 await；输出不能悬借将释放的 Guard。

await_owned_element_projection 消费者覆盖节点投影借用跨 await、边展开、边投影借用跨 await、拥有型输出、非 static 外部 suffix 捕获及 Send 收集。工作区和具体消费者编译、壳芯检查通过。执行芯仍为 todo，取消/Drop/首错的运行证据尚缺；直接过滤/任意值映射/专用投影方法和对应消费者仍待补，X3 不宣称闭合。

2026-11-13 X3 增量：TraversalExt 已补 read_node_context / read_edge_context，AsyncTraversalExt 已补 async_read_node_context / async_read_edge_context，直接委托已有读取步骤。fluent_read_projection / async_fluent_read_projection 用非 static 模型在元素回调直接 Project，并把投影转为拥有型 String，经过边展开和收集；具体消费者编译通过。traversal_read 模块 compile_fail 用例验证临时访问对象的 weight 借用不能作为新上下文逃逸，cargo test -p pi_graph_query --doc traversal_read 为 1 通过；工作区编译和壳芯检查通过。这仅验证直接 Project 调用及当前四个链式入口，不替代专门投影/过滤/任意值映射便利方法；拥有访问对象的 await 业务回调及这些方法仍待补，X3 未闭合。

X3 共同语义已由用户确认：结果位置仍只含 ID；同一稳定视图读取已交付节点/边却缺失时报告 TraversalError::MissingNode / MissingEdge 并终止，投影不匹配仍正常 None。读取失败显式映射 Execution，不当作过滤；临时 Guard/投影借用不逃逸步骤。异步保留读取 Future，真正 await 的业务回调另设计拥有访问对象的入口。

首批声明位于 elements/read.rs：NodeReadContext、EdgeReadContext 与 AsyncNodeReadContext、AsyncEdgeReadContext，以及 read_node_context / read_edge_context 和两个 async_ 入口。业务回调直接借访问对象并消费旧上下文，返回 Some 新上下文或 None 过滤；回调错误终止，位置保持。异步 ReadStep 保存完整输入与在途读取，读取完成后同步回调；输出不能借临时对象，不要求模型 Clone/static。既有 ErrorMap 契约已明确所有一致性错误不映射。执行芯仍未实现。

read_element_context / async_read_element_context 具体消费者以非 Clone、非 static 模型串联节点访问、分叉、边访问与收集；工作区及消费者编译、壳芯检查通过。X3 尚缺直接过滤/任意值映射/Project 便利入口、链式接线、拥有访问对象的 await 回调及相应生命周期拒绝用例，不能以首批接口完成冒充 X3 闭合。

用户明确要求把以下差距全部纳入本轮设计，不以四组能力已有入口认定完整覆盖。参考基准为 https://bryncooke.github.io/graph-api/user_guide/traversal.html 及其 walker/steps.html 所链接的各步骤。同步与异步分别验收；等效表达能力、便利 API、后端接线、可运行实现和行为验证分别记录，不能互相代替。当前回到设计；此前轻审仅适用于旧范围，不覆盖以下新增内容，扩展设计须重新轻审。实现流程尚未启动，不把用户此前同意实现误写为仍未授权。

| 编号 | 本轮必须闭合的需求 | 当前差距及设计验收 |
|---|---|---|
| X1 | 统一图级查询起点 | 已确认并落壳：可选导入 `graph_query::QueryExt` 令图及视图可用 `.query()`，同步/异步共用原 QueryBuilder，衔接按身份、全部元素和显式类型化搜索起点。保留 `query(&view)`；创建不读图，不建立快照。`walker_guide_chains` 覆盖同步图及异步视图上的点调用。`walk_behavior` 已运行验收 Sparse 同步/异步的全图枚举与条件搜索起点；可控后端验证惰性、取消恢复、首错与资源释放。同步/异步边 ID 起点也已运行验收：跳过缺失项、保留顺序和重复、支持后续端点移动；异步检查可取消后恢复且首错终止。 |
| X2 | 带条件的邻接边查询 | `edges` / `async_edges` 及错误映射入口已声明；`.limit_per_anchor(n)` 配额在后端匹配后、下游过滤前生效。`adjacent_chain` / `async_adjacent_chain`、`target_names` / `async_target_names` 覆盖方向、错误接线与限量链；已运行验收逐锚点/整流配额、零限量、方向和取消恢复；自环与平行边见 schema_runtime 及邻接行为用例。 |
| X3 | 元素访问与投影便利层 | `elements/read.rs`、`read_filter.rs`、`project.rs`、`await_read.rs` 承载同步、异步读取及投影；`map_node` / `map_edge` 与异步版本直接输出值。`dedicated_projection` / `async_dedicated_projection`、`await_owned_element_projection` 覆盖借用和真正 await；`element_read_behavior` 的 14 项运行测试覆盖同步/异步节点与边的读取、过滤、投影及拥有型 await：缺失错误、投影不匹配跳过、顺序和重复、首错终止、Guard 释放、取消恢复与 Drop。 |
| X4 | 完整上下文便利方法 | 已确认采用显式快照，不提供默认整模型复制。`push_node_context` / `push_edge_context`（及 async 对应方法）保留原上下文并追加显式回调值 `(旧, 新)`；`mutate_node_context` / `mutate_edge_context`（及 async 对应方法）就地修改拥有的上下文。复用 elements/read.rs 的访问步骤，不新增状态；异步只等待读取。`explicit_context_snapshots` 覆盖八项入口、非 Clone 快照及 Send；context_convenience_steps_keep_position_and_move_owned_context 已运行验收八项入口，验证旧上下文转移、非 Clone 快照、位置保持与节点/边读值。 |
| X5 | 任意值映射与泛型收集 | `values` / `try_values` / `await_values`、`collect_into` 及异步对应入口已实现；同步接标准 Iterator，异步 `QueryStream` 接标准 Stream。`target_names` / `async_target_names` 验证去重收集，`mapped_standard_stream_contract` / `non_unpin_stream_contract` 验证 Stream 接线；`walk_behavior` 已运行验证完整项 Iterator/Stream 和普通 `values_stream`；可失败及 await 值映射与 `try_values_stream` / `await_values_stream` 已运行验收，覆盖错误来源、取消恢复、Drop 和收集。 |
| X6 | 完整链式门面 | 上游常用链式门面已有起点、移动、属性回调、detour、选择、控制、终结、probe/debug、boxed、Iterator/Stream；`walker_guide_chains` / `walker_terminal_methods` 有编译证据。同步/异步 `first`、`count`、`fold`、`reduce` 已运行验收：终结操作 9 项集成测试与 1 项计数溢出单测通过，覆盖不多读、重复计数、顺序/非 Clone 数据、首错与取消清理；通用 `collect_into` / `collect_into_async` 另有 2 项运行测试，验证直接扩展调用方集合、保留顺序和重复、首错及取消释放部分结果。另有 3 项运行测试验收同步/异步 `probe` / `debug_results`：构造惰性、观察成功项、结果透传、首错和取消恢复。扩展自由函数中存在性、flat_map、dedup、expand 及部分错误映射/移动仍未普遍提供点调用；按收敛约定以具体用例决定，不标完整对标。 |
| X7 | 查询后修改的一体化入口 | 已确认同步 `select_and_write(&mut graph, select, apply)`：临时共享借用完成拥有型目标选取，选取失败零写入，释放读借用后委托原 `write_batch`，保留部分失败报告。普通 SparseGraph 删除和单字段索引受控更新有编译消费者，读写错误可异型。异步保留显式选取、构建批次与可恢复 `run`；`traversal_write_behavior` 的 6 项运行测试验证真实 SparseGraph 的选取完成后写入、选取失败零写入、部分失败报告，以及异步单次推进取消恢复、报告只交付一次和 Drop 清理。 |
| X8 | 结果控制的上下文修改 | `control_results` / `async_control_results` 允许就地修改上下文；`await_control_results`、`await_probe`、`await_fold` 允许回调在固定视图上异步读取。`control_mutates_owned_context`、`await_control_reads_current_node`、`await_probe_and_fold_reads` 验证类型与 Send。`control_results_behavior` 的 9 项运行测试已验收三种结果控制：保留/跳过/停止/保留并停止、上下文修改、提前停止不多读、首错和资源释放，以及取消单次异步推进后仍恢复同一次判定。另有 7 项测试验收 `await_probe` / `await_fold`：probe 保留原项、取消单次推进后恢复同一观察；fold 实际异步读取节点并按序消费完整项，空流返回初值，首错或取消释放部分累积；两者均覆盖在途操作的 Drop 清理。 |
| X9 | detour 精确语义 | 上游源码确认：每个子结果交付一次父节点，使用该子结果的上下文；子流为空则不输出父节点。`where_exists` 和输出子位置的 `flat_map` 不等价。已确认并落壳：`detour` / `async_detour` 逐父项构造同视图子流，不重置已耗尽查询。`Detour` 保存父位置与当前子流，接入链式门面；`detour_parent_position` 验证子边结果恢复父节点位置、非 Clone 父上下文与异步 Send。walk_behavior 已运行验收两层父位置、重复输出、空子流、挂起恢复及资源释放。 |
| X10 | 同步/异步后端与可用性矩阵 | 以本文支持矩阵为准；async_sparse_walk、async_walker_behavior、async_search_runtime 和 schema_runtime 提供运行证据。映射视图的异步邻接搜索需要 NodeId: Send，以便 Both 等出向创建成功后才启动入向；不收紧 GraphBase。映射值通用 DSL 和身份敏感条件翻译仍未覆盖；可选 DSL 不作为基本遍历门槛，不能把底层能力算作视图能力。 |
| X11 | 对标示例与完成门槛 | `walker_guide_chains` 覆盖普通两跳与单匹配 detour；其他编译消费者覆盖上下文、去重收集、控制/调试、选择后移动与读后写。`nested_detour_projects` 已补同步/异步嵌套示例：关注者 → 创作者 → 项目，两层回到各自父位置，返回项目拥有型上下文；编译验证同视图两层组合、非 Clone 上下文与 Send，不证明实际位置、重复或空分支行为。`graph-storage/tests/walk_behavior.rs` 已运行验收核心链（14 项通过）：逐锚点限量、两层 detour、选择后继续移动，以及异步邻接 Pending 恢复、首错和 Drop。各组新增能力的运行验收入口见下节收口记录。 |

本表区分设计声明、编译证据与运行验收。基本链路已可编译，X6 扩展门面、X10 视图缺口与 X11 示例仍需逐项判断；没有启动扩展范围独立轻审。推进芯、取消、清理及排序等行为仍需实现后验收。

源码参照：[graph-api 31fd688](https://github.com/BrynCooke/graph-api/tree/31fd688528805093da57099012e290b407ff4e2b/graph-api-lib/src)。`walker/steps/detour.rs` 通过 Waypoint 注入父位置并复用子 walker；`walker/steps/map.rs` 提供元素访问对象和上下文，直接转入标准 Iterator，本库现有 `values` 回调只消费 Traverser；`search/edge.rs` 的 limit 作用于每次锚点搜索，不等于展开后的全流 `take`。本库对应入口已落壳：`map_node` / `map_edge`（含异步读取版）及 `limit_per_anchor`。

X2 首轮决定已确认：采用 AdjacentEdgeSearch / AsyncAdjacentEdgeSearch，锚点、方向和借用条件明确传给后端；EdgeDirection 为 Outgoing / Incoming / Both。用户选择输出顺序由后端决定，不要求双向先出后入或索引恢复邻接顺序；Both 仍按边身份唯一、自环一次，平行边保留。不同输入起点之间不去重。协议位于 graph-core/src/adjacent_search.rs，graph-query crate 根重导出。

X2 组合器声明位于 traversal_adjacent.rs：AdjacentEdges / AsyncAdjacentEdges 持有固定视图、借用条件、方向、上游与错误映射；同步 active 保存当前上下文和迭代器，异步 AdjacentStep 保存 Opening Future 或 Reading 游标及上下文。每个锚点结果读完再处理下一输入，保持该后端顺序，分叉克隆上下文。edges / async_edges 要求本步错误等于链级错误，两个 with_error 入口仅映射本步错误，首次错误清理并终止。四入口均已接入 TraversalExt / AsyncTraversalExt。执行芯仍未实现。

graph-storage/tests/async_read_contract.rs 的 adjacent_chain / async_adjacent_chain 以泛型后端验证 Both 条件查询、异构错误映射、端点和收集的接线，异步收集 Future 检查 Send；工作区和该消费者编译、壳芯检查均通过。具体后端支持按下述接线进度单独验收，不以泛型消费者替代后端支持。

X2 Sparse 具体接线已补：graph-storage/src/sparse_adjacent.rs 的 SparseAdjacentMatches 持有源图、锚点、出入边迭代器、双向自环跳过标志及借用谓词。SparseGraph 实现 AdjacentEdgeSearch；本后端单向保留实际邻接顺序，Both 先出后入，入边阶段跳过自环，不二次调用谓词，无需全局身份 HashSet 或全图扫描。SparseAsyncRead 实现 AsyncAdjacentEdgeSearch，返回已有 SparseAsyncMatches 包装该同步迭代器；谓词 Sync，创建不扫描，推进立即就绪。该后端局部顺序不扩展为跨后端保证。

X2/X10 索引读取边界已由用户确认：补多字段 IndexedGraph 的同步只读拓扑/访问能力，以借用整个 IndexedGraph 的 IndexedAsyncRead 提供内存立即就绪的异步搜索、邻接、端点和节点/边访问。图和索引不复制、不暴露可写旁路，视图及派生对象存活期间相关属性必须稳定；条件搜索检查 Ready，Invalid 报错且不扫描回退。锚点及方向先限定输入域，条件执行可选择索引策略，顺序由后端/条件决定，Both 自环一次。新视图及构造声明已落 graph-index/src/indexed_async_read.rs；其具体读取协议及同步邻接索引搜索仍待接线，未标完成。

索引具体声明接线已补：indexed_read.rs 为 IndexedGraph 转发 NodePresence、NodeAccess、EdgeAccess、EdgeEndpoints、OutEdges、InEdges、OutNeighbors，不依赖索引内容，Invalid 不阻止原数据/拓扑只读访问；不提供可写借用。sync_query.rs 为多字段 Sparse 索引包装实现 AdjacentEdgeSearch，先检查 Ready，再在锚点局部域执行 ExecuteQuery，普通条件不承诺邻接顺序，Ordered 保持其排序。

indexed_async_read.rs 为 SparseGraph 多字段索引包装提供上述七种对应异步能力，以及 AsyncNodeSearch、AsyncEdgeSearch、AsyncAdjacentEdgeSearch；节点/边及配置/schema 要求 Sync，不要求模型 Clone 或 static。条件搜索返回 IndexedSearchCursor，准备可物化，推进立即就绪且无逐项错误。其他后端仅能构造满足条件的视图，不据此宣称已支持异步协议。泛型全生命周期 Send 约束曾导致消费者意外要求 static，已改为具体 Sparse 读取类型，不通过添加 static 限制绕过。

schema_contract.rs 的 indexed_adjacent / indexed_async_adjacent 使用真实多字段包装，覆盖类型化节点搜索→Both 条件边搜索→目标→收集；端点 Infallible 显式映射到 SyncIndexError。工作区及该消费者编译、壳芯检查通过。X2 的协议/组合器/链式门面/Sparse 与索引接线/主要消费者已具备声明落点，仍须扩展设计轻审核查及实现期行为验收；X10 尚须汇总适配视图支持矩阵，不能据此标记 X1–X11 全部完成。

sparse_condition_edges / sparse_async_condition_edges 已用具体 Sparse 类型及捕获非 static 阈值的谓词验证 edges(Both) → target → collect，异步 Future 为 Send。cargo check --workspace、指定 async_read_contract 消费者编译及壳芯检查均通过；新增执行芯仍为明确失败桩，未验证自环和顺序行为。X2 尚缺 IndexedGraph 接线及其消费者；其异步读取视图方案需与 X10 一起确认，不能误标全部完成。

用户要求下列四组能力全部提供同步与异步版本；同时补齐现有 AsyncBfs / AsyncDfs 的未实现部分。

1. 节点与边的类型化结果流、多起点、方向选择、多跳组合；连接现有属性查询、后端搜索和 Project 能力。
2. 随结果传播的上下文、关联子查询，并明确多起点、平行边和不同路径带来的重复结果语义。
3. 区分输出过滤、分支剪枝和整个查询终止，明确限量与提前终止对上游读取的影响。
4. 查询后批量修改、结果检查和调试、类型擦除等便利接口。

异步覆盖上述全部能力，不仅给同步 collect 增加 async 包装。验收必须包含真实异步推进、逐项失败、Pending 取消后恢复和资源释放。

## graph-api Walker 逐项对照

基准为 [graph-api 31fd688 的 walker 源码](https://github.com/BrynCooke/graph-api/tree/31fd688528805093da57099012e290b407ff4e2b/graph-api-lib/src/walker)。上游的 Walker 是节点/边链式查询协议；本库对应的是 graph-query 的 Traversal / AsyncTraversal。graph-walk 的 Walker / AsyncWalker 用于 BFS/DFS 等算法推进，通过 graph-query 的 walk / async_walk 接入查询链作为起点。

| graph-api | 本库对应入口 | 关键差异 |
| --- | --- | --- |
| walk → vertices / vertices_by_id；edges；tail / head | QueryExt::query → all_nodes / nodes_by_id / nodes_by_query；out_edges / in_edges / edges；source / target（及异步入口） | 全图/起点搜索和逐锚点搜索分开；每锚点 limit_per_anchor 与整流 take 不等价。查询条件由后端定义。 |
| filter / map；context / mutate_context | filter_node / filter_edge、map_node / map_edge、map_context、push_*_context / mutate_*_context | 上游的 map 将元素引用及上下文交给普通迭代器；本库值输出保留错误，短期读取 Guard 不可逃逸；read_*_context 保留图位置。上下文在需要分叉复制时才要求 Clone。 |
| detour / Waypoint | detour / async_detour | 都按子结果恢复父位置并带回子上下文。上游重用预构建的子链控制状态；本库每个父结果构造同视图子流。两层示例有编译证据，行为待验收。 |
| reduce / first / fold / collect / count | select_by / async_select_by；first / fold / collect / count 及异步入口 | 上游 reduce 选中原元素后还能移动，对应 select_by；本库同名 reduce 是消费式终结。 |
| control_flow / probe / dbg / take / boxed / IntoIterator | control_results / probe / debug_results / take / boxed / into_iter，及异步控制、boxed_async 和 into_stream | 本库迭代项包含位置及上下文，首错显式交付；异步单次推进须保存在途状态。 |
| walk_mut().…mutate() | select_and_write；异步显式选取后执行 AsyncWriteBatch | 两者均先选取再修改；本库将选取错误、写入错误和部分写入结果分开。 |
| Empty | 空 IDs 起点；已有查询也可 take(0) | 这两种写法可以表达零结果，但仍带原入口的能力约束；没有专用、只要求 GraphBase 的空查询起点。未发现必须新增它的用例。 |

核心路径已有运行证据：`cargo test -p pi_graph_storage --test walk_behavior` 通过 14 项，覆盖同步/异步 follows → created、逐锚点限量（零限量不取输入、下游筛掉不补取）、两层 detour 恢复父位置并保留重复与跳过空分支、同分保留首项并继续走边。可控异步游标验证取消一次 next 后恢复同一邻接操作、首错永久结束，以及 Drop 释放在途资源和部分收集结果。后续新增 6 项标准消费测试，总计 20 项通过：完整项 `into_iter` / `into_stream` 与普通 `values_stream` 已运行验收，覆盖惰性推进、首次错误后永久耗尽、`!Unpin` 查询、最新 waker 与 Drop 清理；可失败与 await 值流再补 6 项运行测试，总计 26 项通过：验证上游/映射错误、按需推进、直接 next 被取消后恢复同一业务 Future、Stream 挂起与 Drop，以及异步收集的顺序、重复和失败清理。全图枚举与条件搜索起点后续再补 5 项运行测试，总计 31 项通过，覆盖孤立节点、平行边、无匹配、跨步组合与异步准备/读取取消恢复；边 ID 起点再补 7 项运行测试，总计 38 项通过：覆盖构造惰性、缺失和重复 ID、自环和平行边、端点移动重新读取、异步取消后恢复同一检查、首错和 Drop。先选取后写入由独立 `traversal_write_behavior` 的 6 项运行测试验收；单字段索引的选取后更新另由 `guide_hash_lookup_and_batch_rename_keep_index_current` 运行验收，确认旧键消失、新键命中原 ID。过滤视图采用惰性 Subgraph；已删除固定结构缓存适配器及其专用测试，不再将该能力列入对标矩阵。

### 新增功能运行验收收口

- X1–X2、X9：`walk_behavior` 覆盖起点、条件邻接、限量和两层 detour，以及查询链挂起恢复、首错与丢弃。
- X3–X5：`element_read_behavior` 覆盖读取、过滤、投影及显式上下文；`walk_behavior` 和 `traversal_terminal_behavior` 覆盖 Iterator／Stream、普通／可失败／await 值及泛型收集。
- X6–X8：`traversal_terminal_behavior` 覆盖终结、观察、类型擦除、Walker 桥接、分支、去重与递归；`traversal_write_behavior` 和 `control_results_behavior` 覆盖查询后写入、结果控制与异步观察／折叠。
- X10–X11：`async_walker_behavior` 和 `async_sparse_walk` 覆盖受控后端及真实 Sparse；`async_search_runtime` 验证映射及子图挂起与错误；`schema_runtime` 验证索引状态、更新、邻接及身份翻译／反向／可见性两种组合。未纳入设计的能力不计入验收。

## 现有基础与约束

- Walker::next 返回 NodeId；Bfs / Dfs 为节点去重的基础遍历，标准迭代器承接结果适配。
- NodeSearch / EdgeSearch 与异步对应协议描述后端类型化搜索；属性查询不等同于结果流上的闭包过滤。
- 同步 OutEdges / InEdges 已有声明；本设计新增的异步边邻接及端点能力见 graph-core/src/async_edges.rs，SparseAsyncRead 的具体声明接线见后文。
- AsyncCursor 已要求取消 Pending 后不漏交付、首次 Err 或 None 后耗尽；新查询组合须维护这些边界。
- AsyncDfs 已声明按邻接正序下降，而同步 Dfs 为兄弟逆序；是否提供统一顺序入口需在设计中明确，不能静默更改现有契约。
- 现有异步 Walker 及 SparseAsyncRead 仍有实现桩，不能计入已完成功能。

## 已确认的结构

保留现有 Walker / AsyncWalker 的基础 BFS/DFS 职责，新增 Traversal / AsyncTraversal 查询层承载四组查询能力。查询入口可适配基础遍历与后端搜索，不修改既有 Walker 的返回类型和去重契约。此项已经用户选择确认。

查询流默认保留重复结果：不同起点、平行边及不同路径可以产生同一节点的多条结果，各自携带对应上下文。需要唯一结果时显式指定去重身份或业务键；基础 BFS / DFS 保持节点去重。同步与异步使用相同规则。此项已经用户选择确认。

## 已确认的结果与上下文模型

源码单一来源：graph-query/src/traversal_item.rs 中的 NodePosition、EdgePosition 与 Traverser。同步与异步共用这些表示，具体查询执行状态另行设计。

- Traverser<P, C = ()> 拥有当前位置和调用者定义的上下文；节点位置与边位置用不同结构体区分，即使底层 ID 类型相同也不能混用。
- 查询流只隐式携带身份，不携带存储访问 Guard；需要属性时通过同一读取视图访问。调用者可显式保存业务数据或借用，生命周期仍受 Rust 类型约束。
- 一对一移动转移上下文所有权；一对多步骤要求 C: Clone，各输出按 Rust Clone 语义取得副本。只有分叉步骤施加此约束，基本结果类型不要求 Clone。
- 共享通过调用者显式选用 Arc 等类型表达；Clone 不等于深拷贝，分支不能承诺任意 C 的底层状态独立。
- 不自动记录完整路径和起点；需要关联来源时显式写入上下文。异步步骤按执行要求施加 Send 约束，不让同步结果无条件受限。

## 已确认的子查询语义

存在性过滤与展开子结果分设入口，同步与异步一致；具体泛型签名已落在 traversal_branch.rs。

- where_exists：对每条输入启动子查询，首个匹配后立即停止该子查询并保留原结果，各输入最多输出一次；正常耗尽而无匹配则丢弃原结果。
- where_not_exists：首个匹配后停止子查询并丢弃原结果；正常耗尽而无匹配才保留原结果。
- 存在性子查询使用上下文临时副本，不把修改赋回主结果；副本中的共享指针仍按其自身语义共享，不承诺副作用隔离。复制入口要求 C: Clone。
- flat_map：输出子查询结果及其上下文，取代原输入；无子结果则无输出，一条输入可产生多条输出。
- 任意子查询失败均传播错误，不能当作无匹配；首匹配短路后不继续主动读取该子查询，释放所持本地资源，已在途远端请求仍按后端取消与回收契约处理。
- 异步子查询的当前输入、游标及待交付结果必须由查询执行状态保留，取消外层推进不能丢弃正在处理的输入。

## 已确认的推进协议

源码单一来源：graph-query/src/traversal.rs 中的 Traversal / AsyncTraversal trait；二者分别关联 Position、Context、Error，并交付 Traverser。它们是推进协议，不是承载隐藏执行计划的通用结构体。

- 同步 next 返回 Result<Option<Traverser<...>>, E>，异步 next 返回完成相同结果的 Send Future。无失败源使用 Infallible。标准同步迭代适配的 Item 为 Result<Traverser<...>, E>，具体适配器声明随源入口一并落地。
- 执行对象绑定同一读取视图，推进不接收可替换的图参数。固定借用不自动保证属性快照，仍须遵循后端一致性契约。
- Ok(Some) 交付结果并保持可推进；Ok(None) 正常耗尽；首次 Err 先终止再报告，之后持续 Ok(None)。错误与耗尽均释放活动子查询及本地在途资源。
- 默认按输入顺序逐条处理；一条输入产生的子结果处理完后再处理下一输入，沿用后端邻接顺序，不默认跨输入并发。
- 异步 Pending 不改变交付承诺。外层 Future 取消后，当前输入、读取操作、子查询、待交付结果以及异步回调操作均须保存在执行对象中；恢复不重新调用已启动回调。
- 取消保留进度而非回滚；远端请求撤销、外部副作用回滚及恰好一次提交不由查询推进协议保证。

执行状态将落在各具体源与组合器的壳中：基础协议不强制所有步骤使用一套带无效组合的统一状态枚举。各适配器的真实字段与状态变体随对应入口落地。

## 已确认的多起点与方向

- 指定多个节点 ID 时，按输入顺序逐条检查当前视图的存在性，缺失或不可见则跳过；重复 ID 保留，初始上下文为 ()，空输入正常耗尽。创建起点不强制预加载全部结果。
- 存在性检查使用 graph-core/src/identity.rs 的 NodePresence / AsyncNodePresence，不强制加载业务属性；异步失败必须传播，不能当作不存在。
- 多跳入口使用 out_edges / in_edges，端点入口使用 source / target；source、target 始终遵循当前读取视图的边方向，不因进入边的方向而交换。
- 同步边展开和端点读取复用 OutEdges / InEdges / EdgeEndpoints；异步对应协议位于 graph-core/src/async_edges.rs，不要求边业务属性访问。
- 邻接交付的边若在同一稳定视图查不到端点，查询层必须报告一致性错误并终止，不得静默跳过。底层端点协议本身仍允许对任意缺失 ID 返回 None。
- 每次节点到边的展开对当前上下文按 Clone 语义分叉；边到源或目标节点是一对一转移。各输入的边结果按后端顺序连续交付后再处理下一输入。

指定 ID 起点的具体声明已落在 graph-query/src/sources/source.rs：NodesById 与 AsyncNodesById 拥有固定视图和按需输入；异步 NodeSourceStep 保存当前身份及在途存在性检查，确保外层推进取消后恢复同一操作。初始化与推进使用明确未实现桩，不表示后端或查询已可运行。

多跳组合器只使用起点绑定的 view，不向每个移动步骤重新传图；不能仅传相同图类型就视为同一读取视图。graph-query/src/traversal_view.rs 的 TraversalView<'g> 由起点及移动组合器实现，返回外部视图生命周期的同一实例。

移动壳位于 graph-query/src/traversal_move.rs：Edges、Endpoint、AsyncEdges、AsyncEndpoint 均实现推进和视图绑定协议；out_edges / in_edges / source / target 及 async_ 前缀对应入口不接收新的图参数。自由函数组合与 traversal_ext.rs 的常用链式入口共享同一行为契约。

同步 Edges 持有方向化迭代器工厂及活动上下文/迭代器，避免自引用。异步 EdgeStep 保留 Opening 和 Reading，方向化工厂只要求所选方向的后端能力；EndpointStep 保留上下文和在途端点读取。工厂捕获外部视图而非执行对象。当前实现均为明确失败桩。

最小组合的目标形式为 target(out_edges(nodes_by_id(view, ids)))，可继续套用 out_edges 和 target；异步使用对应 async_ 入口。起点及组合器只在执行推进时读取。

## 已确认的链级错误模型

源码单一来源：graph-query/src/traversal_error.rs 中的 TraversalError<E>。每条链选择固定 E，各能力错误显式映射进 E，不按步骤嵌套上游错误，也不默认装箱或字符串化。后端错误类型相同时使用恒等映射；不同类型可由调用者定义枚举统一。

指定 ID 起点现统一交付 TraversalError<Infallible> 或 TraversalError<G::Error>，便于后续移动步骤直接传播。Execution 保留执行错误，MissingEdgeEndpoints 表达同一视图中邻接边无法读取端点的一致性错误。类型没有加入边身份载荷，后续诊断信息设计若需要增加身份须明确签名影响。错误映射组合器已落在 traversal_adapt.rs，异步移动的本步错误转换入口见 traversal_move.rs 的 with_error 函数。

## 上下文、过滤与错误适配声明

graph-query/src/traversal_adapt.rs 中 ContextMap、Filter、ErrorMap 分别承载一对一上下文转换、只读结果过滤和 Execution 错误载荷映射，均保存固定 view 与可释放的 (上游, 回调)。同一个结构按上游协议实现 Traversal 或 AsyncTraversal。

- map_context / async_map_context：回调接收当前位置借用和旧上下文所有权，产生新上下文；位置不变，不要求 Clone，可用于保存起点、追加关联身份、修改或移除已有上下文。
- filter_results / async_filter_results：回调只读当前位置与上下文，false 仅跳过输出，不改变上游图展开策略。
- map_execution_error / async_map_execution_error：仅映射 Execution(E) 到 Execution(D)，MissingEdgeEndpoints 原样传播；映射不构成错误恢复。
- 本组回调均为同步闭包，即使上游异步也不在回调中 await。同步回调执行与该结果交付之间不新增挂起点；上游 Pending 仍由上游状态保存进度。需要异步业务读取时使用 traversal_callback.rs 的 await_filter_map，不以本组 async_ 前缀暗示回调可 await。
- 各适配器首次错误或正常耗尽释放上游及回调，随后持续耗尽；所有实现当前为显式失败桩。

异构错误映射缺口已在声明层补齐：异步四种移动分别新增 async_out_edges_with_error、async_in_edges_with_error、async_source_with_error、async_target_with_error。AsyncEdges 与 AsyncEndpoint 保存映射闭包 F，将本步创建/读取错误转入链级 E，上游错误和一致性错误不重复转换。原简便入口使用默认恒等映射函数类型。实现仍为失败桩，尚无运行验证。

## 子查询组合器声明

graph-query/src/traversal_branch.rs 中 Exists 保存原结果及活动子查询；FlatMap 保存活动子查询，两者均保存固定 view、上游与构造闭包。where_exists / where_not_exists / flat_map 及 async_ 对应入口已导出，推进实现当前为显式失败桩。

构造回调同步接收固定 view 与拥有型 Traverser，子查询可以异步推进。存在性复制位置与上下文以保留原结果，展开转移原结果。子查询错误与主链相同，原样传播；存在性只检查首个结果。返回子查询须绑定传入的同一 view 实例，此约束不能只用 Graph 类型相等替代，当前以显式契约约束，未声明运行时自动校验。

单结果子查询源已补声明：graph-query/src/traversal_limit.rs 的 Seed 与 seed / async_seed 接收固定 view 及拥有型 Traverser，保留上下文且不重新检查身份。输入必须是该视图中已有的有效结果，不能把该入口当成任意外部 ID 的验证器。错误类型 E 可由主查询推断，使子查询与主链保持同一错误类型。

## 单结果、限量、去重与迭代声明

- traversal_limit.rs 中 Take / take / async_take 限制成功交付数，零限额不拉取上游，到达限额立即释放上游，不额外拉取探测；Pending 不减少余量，错误不算成功结果且直接终止。后端已经发生的有界预取不保证撤销。 同步/异步运行测试验证零限额、首错、自然耗尽、达到限额释放上游和 Pending 恢复；`walk_behavior` 的双锚点用例验证整流共享一次配额而逐锚点额度分别重置。
- TraversalIter / traversal_iter 将同步查询适配成 Iterator<Item = Result<Traverser<...>, E>>，可复用标准 collect、fold、map 等操作；首错交付一次后释放查询并耗尽。异步消费式终结见 traversal_terminal.rs。
- traversal_dedup.rs 中 DedupBy / dedup_by / async_dedup_by 按显式键保留首结果及其上下文，不克隆原结果。键由同步闭包计算，集合占用随不同键数量增长，终止时释放；重复结果过滤不代表递归剪枝。
- 本组数据字段和推进流程已落壳，所有执行入口仍为明确失败桩，当前编译成功不等于行为验收。

子查询组合示意：where_exists(main, |view, item| take(target(out_edges(seed(view, item))), 1))。存在性操作自身已首匹配短路，显式 take(1) 只是可组合限量示例，不是正确性前提。

## 已确认的结果控制与递归剪枝

用户已确认有界前序深度优先展开：起点深度 0，必须指定最大跳数，按后继查询正序下降，先完成当前起点再处理下一起点。不自动全局去重，环与自环受最大跳数约束；结果流外部去重不降低递归展开工作。

源码单一来源：traversal_control.rs 中 ResultControl / ExpandControl；Controlled 及 control_results / async_control_results 控制普通结果流的保留、跳过、停止、保留后停止。跳过不是剪枝，不能撤销上游已经发生的邻接展开。

traversal_expand.rs 中 Expand / expand / async_expand 使用祖先帧、待判定候选和待下降计划维护进度。控制回调在后继构造前分别决定 emit、descend，达到最大跳数或 descend=false 不调用后继构造；需输出且下降时，先交付候选，再在下次推进创建后继，避免 take(1) 额外展开。后继查询保持相同位置、上下文和错误类型，构造及判定回调为同步闭包。

Stop 释放本操作全部祖先帧和上游，可选交付最后一条；嵌套于子查询时只结束本次子查询，不跨层终止外部主查询。异步 Pending 依赖活动上游与子查询保存读取进度，已完成判定和构造不因恢复重复执行。全部新增执行芯仍为明确失败桩。

## 可 await 的业务读取与转换声明

traversal_callback.rs 中 TryFilterMap / try_filter_map 为同步可失败转换，AwaitFilterMap / await_filter_map 为可 await 的串行转换。回调接收固定 view 和拥有型 Traverser，可在同一位置类型内改变身份、上下文类型；返回身份归属由回调保证，不自动验证。Some 交付，None 仅跳过，回调 E 包装为 Execution 后终止，上游错误直接传播。

异步 CallbackStep 保存 Pin<Box<U>>，Future 自己拥有当前输入并可借用外部 view，不借用回调对象或执行状态。开始等待前保存操作，取消外层 next 后不重启回调；操作返回 Some 时在同一次 poll 交付，None 则继续上游，错误先释放在途操作和上游再报告。用户显式放入上下文的 Guard 或共享指针仍由其类型与后端共存契约约束。

节点属性读取复用 AsyncNodeAccess，边属性读取新增 graph-core/src/async_access.rs 的 AsyncEdgeAccess，返回就绪 EdgeRef，支持同步属性访问及 Project，不让仅需端点的步骤强制读取边属性。SparseAsyncRead 已声明接线，执行芯未实现；本组初始化与推进仍为失败桩。

业务过滤可用 await_filter_map(upstream, |view, item| async move { /* 读取属性，映射错误，匹配则 Ok(Some(item))，否则 Ok(None) */ })。不将任何 I/O 错误默认视为不匹配；缺失身份由回调按业务规则显式处理。

## 已确认的消费式终结与检查

用户确认消费式终结：traversal_terminal.rs 的 collect / first / fold / reduce 及 _async 对应入口拥有查询。collect 保留完整结果顺序，first 只推进一次，fold 空结果返回初值，reduce 空结果返回 None。查询错误使终结操作释放查询及部分累积值后返回 Err，不把部分结果当成功。归约回调为同步闭包，不额外引入可 await 回调。

异步终结 Future 创建时不推进，取消时放弃查询、部分集合与累积值，不承诺终结操作恢复或副作用回滚。需要可恢复累积时，调用者自行持有查询和累积值，使用取消安全的 AsyncTraversal::next。此边界与组合器自身可恢复的推进语义不同。

traversal_probe.rs 的 Probe / probe / async_probe 在每条成功结果交付前调用一次同步只读检查；debug_results / async_debug_results 输出位置及上下文 Debug 到标准错误，不自动读取图属性，不改变结果顺序。不为 Err/None 调用检查；终止释放上游与回调。上述执行芯仍为明确失败桩。

## 类型擦除声明

traversal_boxed.rs 的 BoxedTraversal / boxed 和 BoxedAsyncTraversal / boxed_async 擦除具体组合器类型，保留 Position、Context、Error 及 TraversalView。外部视图生命周期 'g 与所持查询生命周期 'q 分别表达，不强制 'static。同步装箱不无条件要求 Send。

异步内部 ErasedAsync 使用对象安全的装箱推进 Future 转接 AsyncTraversal，不改动原公开推进协议。Pending 进度由被持有的原查询保存，丢弃外层转接 Future 不丢弃查询；Drop 包装对象或首次错误/耗尽才释放查询。当前转接、构造和推进均为明确失败桩，需在实现期验证生命周期、逐项错误与取消行为，不能以声明编译通过冒充运行验证。

## 已确认的批量修改边界

采用两步式选取与写入：先完整收集拥有型目标（ID 与所需上下文），释放查询和读取借用，再按顺序写入。选取失败不开始写入；同图独占写入要求目标不保留该图的借用或 Guard。

不隐式去重，同一身份出现多次就写多次；需要唯一目标时先显式去重。通过后端公开编辑或属性替换能力维护索引，目标失效按写入错误处理，不静默跳过。首错停止并返回已确认成功数、失败目标与剩余目标；不默认回滚，失败目标是否部分生效由后端说明。

异步执行对象须持有在途写入 Future，取消等待后恢复同一次操作；Drop 整个执行对象放弃后续目标，但远端在途写入可能仍生效，不自动重试。

traversal_write.rs 声明 write_batch、async_write_batch、AsyncWriteBatch::run，以及 WriteFailure / WriteReport。同步回调借用目标；异步回调消费目标并返回拥有输入的 Future，失败时通过 WriteFailure 归还原目标，避免要求上下文 Clone。异步执行状态直接保存未启动队列、成功数及 WriteStep 的在途 Future；报告交付后持续返回 None。Future 不借回调自身，可捕获外部写入会话或共享句柄；单个独占句柄跨 await 的兼容性须由后端接线验证。选取复用 collect / collect_async，消费查询后再调用写入入口，不新增同时持有读写借用的包装。所有执行芯仍为明确失败桩。

## 后端搜索接入与能力缺口

已确认搜索起点惰性准备：sources/search.rs 的 nodes_by_query / edges_by_query 与两个 async_ 入口构造不执行搜索；第一次推进启动准备，准备失败交付一次 Execution 错误后耗尽。保持后端顺序与按身份唯一性，不重新检查身份；单位上下文。异步准备 Future 保存于执行对象，取消推进后恢复同一次准备。同步搜索可能物化结果，take 不保证降低准备成本。

NodeSearchSource / EdgeSearchSource 保存同一外部视图、条件与迭代状态；AsyncNodeSearchSource / AsyncEdgeSearchSource 另持有准备 Future 或游标。异步条件须 Sync，异步查询的位置身份须 Send；不要求同步身份 Send。当前仅声明，执行芯未实现。

当前接线事实：SparseGraph / GridGraph 已有同步搜索入口；graph-index/src/sync_query.rs 有索引搜索声明但执行芯仍是设计桩。SparseGraph 已补 NodePresence 声明；graph-storage/src/async_read.rs 的 SparseAsyncRead 在原 AsyncOutNeighbors / AsyncNodeAccess 之外，已补 AsyncNodePresence、AsyncOutEdges、AsyncInEdges、AsyncEdgeEndpoints、AsyncEdgeAccess、AsyncNodeSearch、AsyncEdgeSearch 声明。新增执行芯均未实现，不能把 trait 接线编译通过视作后端运行可用。

SparseAsyncEdges 直接持有源图 SparseEdges 和耗尽标志，入/出边创建选择实际邻接顺序，不物化邻接；游标轮询立即就绪，无预取，多个游标与节点/边访问对象可共存。端点与访问对象复用同一稳定源图，不克隆权重，不读取业务模型来判断身份存在性。Sparse 的代际键不编码图归属，调用方须保证身份来自同图，无法辨别另一图偶然同值身份。后续用真实组合编译用例与实现期行为验收验证接线。

SparseAsyncMatches 保存同步匹配迭代器及耗尽标志，沿用 SparseGraph 的借用权重谓词和身份枚举顺序；创建不扫描，推进惰性扫描至下一匹配，不建索引或物化全部结果。谓词需 Sync，不要求模型 Clone 或借用 static；单次轮询可能扫描很多不匹配项，立即就绪不代表固定时间或公平调度保证。

graph-storage/tests/async_read_contract.rs 的非执行消费者覆盖同步/异步搜索起点、多 ID 起点、出入边、源/目标端点及 collect，异步收集 Future 另有 Send 编译约束。模型未派生 Clone，条件捕获非 static 借用。已运行 cargo check --workspace、cargo check -p pi_graph_storage --test async_read_contract 和壳芯检查，均通过；这些函数不执行，因此仅验证类型接线，不证明搜索行为、顺序或取消实现。

写入可复用 graph-core/src/edit.rs 和 mutation.rs 的公开能力；PropertyReplace 只替换模型字段，不独立维护图索引，不应直接作为索引图批量写入出口。GraphRemove 对缺失身份返回 Ok(false)，批量写入回调须显式转换成目标失效错误以满足已确认契约。Walker 桥接须固定原图、保留旧顺序及节点去重，不得以新递归查询的前序顺序覆盖旧同步 DFS 的兄弟逆序。

## Walker 查询桥接声明

traversal_walk.rs 的 WalkSource / walk 接收同一图及已有 Walker，输出其剩余节点序列和单位上下文，不重新初始化或检查身份。同步 Walker 不保存图，调用方须保证传入的是原图，保持其稳定拓扑前提；桥接后绑定固定读取视图。AsyncWalkSource / async_walk 从 Walker 的 TraversalView 取得原视图，不另接收图参数，避免绑定到其他实例；AsyncBfs / AsyncDfs 已补该视图协议。异步错误包装为 Execution，取消推进保留原 Walker，首错或耗尽释放状态。所有桥接芯仍未实现。

桥接只包装结果，不统一算法差异：同步 Dfs 保留邻接兄弟逆序，AsyncDfs 保留原已声明的邻接正序，每个 Walker 自己负责节点去重。graph-storage/tests/async_read_contract.rs 已补同步和异步 BFS/DFS 的桥接及后续多跳组合编译消费者，不能将编译检查当作顺序或取消行为验收。

## 验收场景

### 实现期测试的风险分工

- 壳行为测试经 nodes_by_id / nodes_by_query → 移动 → where_exists / flat_map / expand → take / collect 的最高合适公共入口，验证重复与顺序、过滤和剪枝差异、局部 Stop、首错耗尽、短路不额外读取。同步用 SparseGraph；真正 Pending 和逐项错误用实现 AsyncNodePresence / AsyncOutEdges / AsyncEdgeEndpoints / AsyncNodeSearch 及 AsyncCursor 的可控测试后端注入，不在组合器内部增加测试专用公共抽象。
- 异步壳测试手动 poll next，分别在准备、邻接读取、子查询和业务回调挂起后丢弃等待 Future，再推进同一对象；用启动次数、读取次数、交付序列和 Drop 计数检查无重复回调、无漏项与资源释放。另测丢弃 collect_async Future 放弃整条查询，区别于取消 next。
- write_batch / AsyncWriteBatch::run 的壳测试验证先完整选取后写、重复目标、首错报告及剩余顺序、目标失效、取消等待恢复同一操作、Drop 执行对象不再启动后续目标；真实受控后端测试承接索引一致性，远端提交不确定性不伪造回滚或恰好一次保证。
- 芯单测补充复杂且不易由小图穷举的局部状态：递归帧恢复与深度上界、回调只启动一次的阶段迁移、计数 checked_add 的上限边界。计数溢出用芯内私有计数原语或测试注入已有计数，不要求实际枚举 usize::MAX 项，不为测试增加公共计数初值参数。芯单测不能替代上述跨步骤公共行为测试。
- 现有非执行消费者只覆盖泛型与生命周期；generic_movement 另验证满足同步移动入口约束后可继续组合并终结，未运行行为验收。

四组能力声明自查：类型化节点/边流、多起点、多跳对应 traversal_item/source/search/move/walk；上下文及子查询对应 traversal_adapt/branch；输出过滤、剪枝和终止对应 traversal_adapt/control/expand/limit；批量修改、检查调试和装箱对应 traversal_write/probe/boxed。同步及异步均有入口。此映射仅说明设计落点，不代表功能已实现或独立轻审通过。

属性衔接的编译覆盖：graph-index/tests/schema_contract.rs 将已有类型化属性条件接入 nodes_by_query 并 count；graph-storage/tests/async_read_contract.rs 的 projected_search / async_projected_search 将权重谓词搜索接入业务回调，在访问对象存活期间调用 Project，仅输出投影是否匹配，不让借用输出逃逸。索引后端目前仅有同步搜索声明，未据此宣称已有异步索引后端或任意索引图多跳能力。

递归与回调编译覆盖：recursive_path / async_recursive_callback_path 将真实 Sparse 节点源、有界递归、seed 后继、多跳、剪枝/Stop、take 和异步节点读取回调接到 collect；mapped_movement_path 将源的 Infallible 映射到业务链级错误，再通过两个 with_error 移动入口显式转换本步错误。仅检查闭包返回类型、固定视图生命周期与 Send，不证明分支控制、短路、错误映射次数或 Pending 恢复行为。已清理前文关于异步边能力、await 回调、异步终结尚待声明的过期描述。

链式调用门面已确认并落在 traversal_ext.rs：TraversalExt / AsyncTraversalExt 直接返回现有组合器，不新增执行状态。异步方法保留 async_ 前缀或 _async 后缀，与既有自由函数一致，避免 Seed 等双协议类型在同时导入扩展 trait 时产生同名歧义。当前提供多跳、上下文、过滤、限量、装箱、收集和计数方法，复杂子查询及异构错误仍可用自由函数组合；不复制对应执行算法。fluent_sync / fluent_async 编译消费者覆盖链式顺序书写、双 trait 同时导入及异步终结 Send。

计数终结已确认并落在 traversal_terminal.rs：count / count_async 消费查询，重复结果逐条计数，空流返回 0，不缓存结果集合。CountError 区分 Query(原查询完整错误) 与 Overflow，不改链级错误类型；只有收到第 usize::MAX + 1 条成功结果才报告溢出，不提前饱和或静默回绕。异步取消放弃查询及部分计数，与其他消费式终结一致。编译消费者 count_path / async_count_path 检查具体后端调用及 Send，执行芯仍未实现。

跨模块编译证据：graph-storage/tests/async_read_contract.rs 已加入 context_branch_boxed / async_context_branch_boxed，检查起点身份和非 static 标签上下文经分叉、存在性子查询、展开及装箱后仍可收集；select_then_write 检查收集消费查询后可独占修改原图，并显式把删除 Ok(false) 转换为目标失效错误；owned_async_write 检查非 Clone 目标由 Future 拥有、失败归还目标、借用外部会话及 run 的 Send 约束。这些消费者通过 cargo check -p pi_graph_storage --test async_read_contract，只检查签名和调用端所有权，不执行查询或写入，不证明实现芯的可行性、顺序、取消或索引一致性。

- 多起点按关系执行两跳查询，同时保留起点、关联节点和最终节点。
- 平行边、菱形路径、自环和有环图中，验证默认结果与显式去重的区别。
- 子查询无匹配、多个匹配及嵌套时，验证保留原结果与输出子结果的不同语义。
- 过滤当前结果不剪枝，剪枝不终止其他分支，终止不再向上游请求新结果。
- 同步与异步在相同明确顺序和一致读取视图下给出对应结果。
- 对创建游标、读取邻接、子查询和异步回调分别注入 Pending 与错误，验证恢复无漏项及错误后终止。
- 批量修改通过正确后端能力维护属性索引；验证读取失败、写入失败、取消和部分完成报告。
- boxed 后保留结果、上下文、错误及终止语义；probe / 调试不改变结果与顺序。

2026-11-12 独立 design 轻审第 3 轮通过：范围为本文、graph-query/src、graph-core/src、Sparse/异步读取及独立身份模块、两个编译消费者。已解决同步移动入口错误约束、旧壳逻辑归属、重复混合流程、子查询选择与终止契约及测试风险分工。工作区编译、两个消费者编译、壳芯检查与 diff 检查通过；storage 既有回归 7 项通过。审查者只读核查源码及所提供证据，未亲自运行命令。

旧范围四组查询能力、Sparse 读取接线及主要组合编译消费者已落声明，执行芯未实现。用户已同意实现，随后要求补齐完整查询体验并重新设计；目前实现流程未启动，按 X1–X11 扩展范围继续设计，旧轻审不覆盖扩展范围。当前未提交或发布。
