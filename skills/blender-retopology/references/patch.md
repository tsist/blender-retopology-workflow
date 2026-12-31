# 选区预览与接收

先执行[工作台的版本准备](workbench.md#确认版本)，得到 `$ctl`、`$kit`、`$jobs`、`$out`、`$bl`、`$offline`、`$skill`。预览在独立后台计算。只读结果含布局、极点位置和测量值。查看实际布线时在新工作副本中接收候选并出图。日常窗口不用切换。

## 最短可跑示例

下面以套筒演示从一张种子面预览。实际任务先用 `retopo inspect` 认清对象和工作状态。新件从 `data.state.meshes` 取精确名字、面数、共享数和修改器类型。清单最多 64 件，活动网格优先，核对 `mesh_count` 与 `metres_per_unit`。清单不完整可再用 `retopo-person inspect` 读网格名。已有工作台省略 `start`，保留需要的 `mark`。只有新物体能直接套用建档步骤。

```powershell
& $ctl discover --action retopo.patch_preview
& $ctl --jobs-dir $jobs retopo describe --action patch_apply
$src = Join-Path $kit 'Sleeve.blend'
$info = & $ctl --jobs-dir $jobs retopo inspect $src | ConvertFrom-Json
if ($LASTEXITCODE -or !$info.ok -or $info.data.state.revision -ne 0) { throw '确认使用未开始的练习件' }
$info.data.state.meshes | Format-Table name,faces,users,modifiers,shape_keys,uv_layers
$key = $info.data.input_sha256
$op = @{action='patch_preview'; seed_face=0; angle_deg=20; size_mm=2.75}
$doc = @{actions=@(@{action='start';object='Sleeve'},$op)}
$path = Join-Path $out 'preview.json'
$doc | ConvertTo-Json -Depth 12 | Out-File -LiteralPath $path -Encoding utf8NoBOM -NoClobber
$r = & $ctl --jobs-dir $jobs retopo preview $src --expected-sha256 $key --request $path | ConvertFrom-Json
if ($LASTEXITCODE -or !$r.ok -or $r.data.persisted) { throw $r.error.message }
$p = $r.data.preview
$p | Select-Object selected,boundary_segments,outside,rejected
$p.options | Format-Table id,profile,offset,rows,quads,step_mm,near_poles,min_clearance_mm,max_sample_mm,max_aspect
```

套筒应选中 64 张三角，区外 448 面。目标排距 2.75 mm 时第一稿四排，每圈 32 段。实际工作要读 `selected_faces`、`resolved_sides`（若有）、`options` 和 `rejected`，确认编号指向本次候选。前置只允许 `start` 和 `mark`，最后一项是 `patch_preview`。预览不保存新候选或标记。

```powershell
$choice = 0
if ($p.selected -ne 64 -or $p.options[$choice].quads -ne 128) { throw '练习件范围或方案不符' }
$op.action = 'patch_apply'
$op.token = $p.token
$op.choice = $choice
$apply = Join-Path $out 'apply.json'
$dst = Join-Path $out 'sleeve-patch.blend'
$doc | ConvertTo-Json -Depth 12 | Out-File -LiteralPath $apply -Encoding utf8NoBOM -NoClobber
$accepted = & $ctl --jobs-dir $jobs retopo run $src --expected-sha256 $key --request $apply --output $dst | ConvertFrom-Json
if ($LASTEXITCODE -or !$accepted.ok -or !$accepted.data.reopened) { throw $accepted.error.message }
$s = $accepted.data.state
if ($s.stale -or $s.source_changed -or $s.last.unchanged -ne $p.outside) { throw '原件或区外状态不符' }
$s.last.option
```

使用 `data.preview.token`，工作台 `state.token` 另用于单步版本约束。确认时只改最后一步的动作名并加入 `token` 与 `choice`。换原件、对象、标记、选区、参数或工作版本后重新预览。应用失败不改原件。接受后从 `state.last.patch_faces` 和 `pole_vertices` 取新编号，不能继续沿用旧面号。`back` 退回一步，前置的标记仍在。

## 选择形状与尺度

倒角波纹或扭曲面带超差见[轮廓与高光](contours.md)。`rim`、`rim_fit` 和 `faceted` 都显式开启，公差不超过 0.01 mm。`max_sample_mm` 只量控制面。`rim_fit` 接收时再验 `state.last.fit.bound_mm`，另开进程用 `check_rim_fit.py` 核对真实二级曲面和移环响应。

| 需要表达的意图 | 参数和限制 |
|---|---|
| 指定范围 | `faces` 是当前候选的零起始面号。省略时用已标坏区，或给 `seed_face` 配 `angle_deg`，默认按相邻面 20° 逐步扩选。种子不能替代范围复核。 |
| 一排封闭侧壁 | `mode: "strip"` 支持现成四边面或可安全配对的三角。两端等段，不能分叉。可用世界方向 `axis` 核对切分方向。锐边可沿原方向分段，手工锁边、主线和加密标记受保护。 |
| 平面过渡 | 默认 `auto` 可识别四直边单片和不等段的同心孔带。可显式指定 `mode: "transition"` 和 `sides: [[...],[...]]` 两条同向顶点链，闭环按相应起点排列。开链左右现存边数决定排数。含旧内部点可重建。固定边界总段数为奇数必拒绝。 |
| 密度 | `rows` 为整数排数，或 `size_mm` 为目标排距，不能同时给。都省略时参考原边界段长。目标边长不承诺每条边等长。开边侧链固定时先满足边界。等距稿看 `step_mm`，支撑稿两端排距更短，字段是平均值。 |
| 避让 | `avoid_edges`、`avoid_faces` 用原候选编号，`avoid_points` 用世界坐标三元组数组，单位米。锁边、主线也参与。设 `clearance_mm` 为目标距离。优先减少侵入数和不足量，达标后再比较尺寸与面形。极点统计新增或连接数变化的非网格开口点，可能包含选区边界。只列前 24 个极点位置。 |
| 适用范围 | 静态无修改器副本。普通面带保留区外数据。平面过渡对选区点组、UV、颜色、定制法线有额外限制，不能擅自删数据。只有确认整片为同值平面折痕并要延续时才设 `carry_crease: true`。 |
| 拒绝与择优 | `limit` 默认 3，最多 8，保留不同可行稿。对已指定的真实尺寸误差预算可用 `max_error_mm`，默认 0.01 mm。双向采样不保证全局最大误差，另查细分后的实际截面。所有结果仍有 `near_poles` 时先看位置，必要时换分区。 |

四边面率不能判断极点位置。平面三角扇两端分别 6 段和 8 段、两侧各 6 段时，可设 `rows=6`，以 `limit=5` 比较过渡位置。将高光区量得的点或面传给避让参数。若原面只需要去对角或要保点序，回到[工作台选路](../SKILL.md)。

## 看图再决定是否采用

下方局部对照图脚本需要 Windows 微软雅黑字体（`C:/Windows/Fonts/msyh.ttc`）。缺字体时，在 Blender 中用同机位、同光照查看控制线框和二级细分，保留对照图。该字体不影响几何生成。

只适用于本次从原件 `start` 开始的对照。若从已有手调稿继续，改前对象使用**应用前的候选名**。视线 `view` 为目标指向相机的世界向量。默认用 `suggested_view`，它取选区平均朝向，封闭带朝向抵消时用首面法线。若遮挡或沿轴看不出排数，改成斜视，例如 `@(0.32,-1,0.2)`。脚本只画选区及邻面，统一平滑显示完整控制笼求值后的二级细分。平面条光可能是单色，检查 UV、遮挡与最终材质需回到完整模型。

```powershell
$review = Join-Path $out 'patch-view.json'
@{source=$s.source; candidate=$s.candidate; before=$p.selected_faces; after=$s.last.patch_faces;
  view=$p.suggested_view; out=(Join-Path $out 'patch-view.png')} |
  ConvertTo-Json -Depth 6 | Out-File -LiteralPath $review -Encoding utf8NoBOM -NoClobber
& $bl @offline $dst -P "$skill/scripts/compare_patch.py" -- $review
if ($LASTEXITCODE) { throw '对照图未完成' }
```

先核可选环和区外，再看条光断点与孔圈。切分后若一圈不能独立改动，或热区出现密集折线，就退回并换路线。命令成功与另存重开只能说明工程可继续核查。
