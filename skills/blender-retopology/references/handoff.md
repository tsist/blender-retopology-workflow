# 分件队列与外观交接

路径沿用[工作台](workbench.md)。输入放在项目内，按物体逐项指定。需要原密度复核的部分不能用代理网格代替。先在一件上确认预算、误差和约束，合格后再排队。

## 选择路线

| route | 输入与风险 |
|---|---|
| guided | 无工作台历史的静态网格，最多 25 万面。按分区做草稿，不能替代人工标记过的局部计划。 |
| ring | 同样要求没有正在接续的工作台历史。options 使用 segments 和 diameter_mm，前提和配合检查见[独立旋转件](layout.md)。 |
| repair | 当前可见且活动的已接收工作台候选，已经标坏区，物体模式。不要把 source 的物体名写成 object。 |
| auto | 闭合、定向、单连通三角流形。target_triangles 是简化阶段三角目标上限，手填 1,000–480,000 且小于输入，不等于成品四边面数。max_error、p95_error 按局部坐标单位。输出即使全部四边也要检查非四价点、特征、薄壁和可改性。 |
| patch | 在原密度三角网上仅配对一小片。用零起始 seed 面号、max_quads 上限 2–512、protect 面号和 lock_edges 边号。原三角化无法保留时先回到工作副本处理。 |

只有包含 auto 的队列需要两个原生计算库，即使混合队列里只有一项 auto 也需要。使用附带计算库的 Windows x64 发行包，或按仓库说明运行 `scripts/build_native.ps1` 在本机构建。只用 guided、ring、repair 或 patch 时无需编译。

高密度 auto 与 patch 用单场景单物体的独立纯几何副本，正向均匀缩放，无父级、修改器、形态键、材质或 UV。不能删除唯一副本中的数据来满足入口。保留原密度参考和原图依赖，先确定外观接回方式。高密度结果只保留纯几何候选且默认不渲染。渲染前另存工作副本，打开结果的渲染可见性并核对外观。普通静态路线渲染通常仍取原件，角色贴合会切给结果。三者都要逐项核实。普通多零件工程每项保存一个新的独立工程，不能想当然把所有结果当作已合并的整机。

## 运行与恢复

先按[工作台](workbench.md)运行 `& $ctl examples` 创建练习件。

```powershell
& $ctl discover --product retopo-queue --actions
$q = 'trial-' + [guid]::NewGuid().ToString('N')
& $ctl --jobs-dir $jobs retopo-queue init "$skill/assets/examples/queue.json" --queue $q
if ($LASTEXITCODE) { throw '未成功建队' }
$q
& $ctl --jobs-dir $jobs retopo-queue run $q
$code = $LASTEXITCODE
$status = & $ctl --jobs-dir $jobs retopo-queue status $q | ConvertFrom-Json
if ($LASTEXITCODE -or !$status.ok) { throw '未查到状态' }
$status.data.complete
$status.data.parts | ConvertTo-Json -Depth 6
```

[清单](../assets/examples/queue.json)用同一小套筒比较两种路线。换件另建清单和队名。items 包含 1–500 项，每项 id 唯一、source 指向项目内 .blend、object 使用实际网格名、route 和需要的 options。示例由 init 读取文件并计算摘要。实际任务建议在每项固定 sha256，用 `(Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()` 获取。队名和 id 仅用英文、数字、短横或下划线，1–60 字符。运行产物在 `$jobs/retopology/queues` 下对应队名内。省略 `--jobs-dir` 时基目录为项目的 `runtime/blenderctl/jobs`。换终端后先恢复原 `$jobs` 和 `$q`。

不同的作业目录可含同名队列。续跑时使用原版本、作业目录和队名，先查 status，并保留原件和队列备份。

- 同队单写者。工具代码或计算库变动会阻断续跑，核实后用新队名重建，不要搬用旧版队列。需要取消时，另一终端用同路径和队名执行 `& $ctl --jobs-dir $jobs retopo-queue cancel $q`，等待原进程退出后再读状态。未完成的单件从头计算。恢复执行 `& $ctl --jobs-dir $jobs retopo-queue run $q`。已完成件应跳过。
- run 退出码 2 是请求拒绝，3 且 `ok=true`、`data.complete=false` 表示有未完成件。如果 `ok=false`，根据 `error` 排查缺失文件等错误。status 的 ok 代表查到状态，必须另看 data 内的 running、complete 和每件的 status、attempt、error、output。失败原因已解除且输入和引擎未变时才用 `& $ctl --jobs-dir $jobs retopo-queue run $q --retry`。冲突不能靠重试解决。
- 版本变化或成品被手改，要保留现场和已认可的副本，按新输入另建队列。不要编辑队列数据库、工作中的暂存文件或计划。停机后复核所有已完成件和原始输入。记录峰值、实际时间、重试和返修，不把单项耗时当完整制作工时。

## 外观去向

开工前和改稿后都记录点、边、面角、材质索引、活动 UV、显式 UV 节点、贴图、法线、顶点组、形态键和驱动去向。网格版本无法替代外链贴图版本。外观预检当前只提供 inspect。将 `$name` 设为实物名，目标在场景内可见。

```powershell
& $ctl discover --product retopo-appearance --actions
$key = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
$appearance = & $ctl --jobs-dir $jobs retopo-appearance inspect $src $key $name | ConvertFrom-Json
if ($LASTEXITCODE -or $appearance.data.sha256 -ne $key) { throw '检查失败或版本改变' }
$appearance.data.material
$appearance.data.uv
```

1. 逐槽查真实使用面数、节点接线、图片可用性、共用者与通道。再看求值曲面的渲染 UV。材质可读但没有 UV 的纯色样件也会返回缺 UV。多图幅、重叠、长方形图及指定其他 UV 的节点另核，不能把命令退出当外观通过。
2. 只消对角线时检查原两三角是否同材质、接缝、平滑及面角是否兼容。点位相同不保证新四边面再次三角化时使用同一条对角。需要复用数据时核对逐角映射、对角、法线、切线方向和实际接缝。保护完好的部分。
3. 改段或全新铺线后，把只读高模、候选、区域对应、禁投层和误差预算交给 UV 与材质工具。重新规划接缝、展开、查棋盘拉伸与边距。按部位隔离投射，先看覆盖和命中来源，再排查串层、文字断裂、凹槽漏色与法线接缝。只重烘受影响区域，另起空工程从导出图复核。缺图时明确只能验形。外观预检不含任意网格自动烘焙器。
4. 对照同机位原图与接回版，解码颜色、粗糙度、金属度，法线转到同一空间比方向。以往车轮样件中，旧图直接套新 UV 会出现碎色，简单缩图也丢细节。保住原像素网格并按可追溯三角恢复两侧切线后改善。不能把样件误差当通用容差。

## 角色与变形

同母模要求保序时冻结点号、连接、左右标志和形态键，按嘴唇上下、眼睑内外、衣物和身体分层。若要全新布线，先规划眼口闭环、肩胯与屈伸侧的支撑，再交试绑、闭眼、张嘴和弯曲。按[角色布线与接手](character.md)选择本包的保序贴合、分区作业或未绑草稿局部返修。必须验证真实动作与外观。
