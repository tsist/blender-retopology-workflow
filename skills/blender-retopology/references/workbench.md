# 工作台与后台共用的操作

## 确认版本

**游戏母版和 LOD 另有入口。** 先看[版本选择与失败转向](game-lod.md)。`retopo_v7.ps1` 和 `retopo_v7r.ps1` 随完整源码运行，使用匹配的宿主和工程。下文的普通侧栏、`retopo open`、选区重铺、队列与版本号不能用于判定这两条路线是否可用。

需要 Windows x64、PowerShell 7、Blender 5.3.0（构建 `02f0899d78e3`，含配套 Python 3.13 和 NumPy 2.3.4）和[配套仓库](https://github.com/tsist/blender-retopology-workflow)。在仓库根目录启动，或先把 `$env:RETOPO_ROOT` 设为仓库根的绝对路径。把 `$env:BLENDER_EXE` 设为 blender.exe 的绝对路径，供命令行与检查脚本共用。主入口也接受优先级更高的 `--blender`，未指定时会查找默认安装目录。技能单独安装时，可把 `$env:RETOPO_SKILL` 设为含 SKILL.md 的目录，否则使用仓库内置副本。先运行本节，再按需跳到[可复跑的小样](#可复跑的小样)、[批处理](handoff.md)或[角色贴合](character.md)。不要复用日常 Blender 窗口。

```powershell
$root = if ($env:RETOPO_ROOT) { (Resolve-Path -LiteralPath $env:RETOPO_ROOT -ErrorAction Stop).Path } else { $PWD.Path }
$env:RETOPO_ROOT = $root
$skill = if ($env:RETOPO_SKILL) { (Resolve-Path -LiteralPath $env:RETOPO_SKILL -ErrorAction Stop).Path } else { Join-Path $root 'skills/blender-retopology' }
if (!$env:BLENDER_EXE) { throw '请先设置 BLENDER_EXE' }
$bl = (Resolve-Path -LiteralPath $env:BLENDER_EXE -ErrorAction Stop).Path
$ctl = Join-Path $root 'blenderctl.ps1'
$kit = Join-Path $root 'tools/blenderctl/retopo_runtime'
foreach ($f in @($ctl, $bl, "$skill/scripts/view.py", "$kit/worker.py")) {
    if (!(Test-Path -LiteralPath $f -PathType Leaf)) { throw "缺少 $f" }
}
$out = Join-Path $root ('runtime/audit/retopo-' + [guid]::NewGuid().ToString('N'))
$jobs = Join-Path $out 'jobs'
New-Item -ItemType Directory -Path $jobs | Out-Null
$offline = @('-b','--factory-startup','--offline-mode','--disable-autoexec','-t','4','--python-exit-code','1')
$env:TEMP = $env:TMP = (Resolve-Path -LiteralPath $out).Path
& $ctl discover --product retopo --actions
& $ctl discover --action retopo.patch_preview
& $ctl --jobs-dir $jobs retopo preview --help
& $ctl discover --action retopo.repair
& $ctl --jobs-dir $jobs retopo describe
& $ctl --jobs-dir $jobs retopo run --help
```

本手册对应 1.3.0。遇版本或参数变化重读实际帮助。离线命令同步执行。后台 `inspect`、`preview` 及工作台、角色的 `run` 可在产品名前加 `--timeout`，每个 Blender 进程单独按秒计时。写入只用仓库 work 或 runtime/audit 下的新副本。输出先看退出码及 `ok`，再读 `data`。

首次练习时在仓库根运行以下命令，在本机创建 `Sleeve.blend` 与 `Calibration.blend`。已有文件不会被覆盖。自有工程无需这一步。后面的套筒、角色和队列示例均依赖这两个练习件。

```powershell
& $ctl examples
if ($LASTEXITCODE) { throw '检查练习件生成结果' }
```

## 从交付的工作稿接手

把 `$src` 设为与仓库同盘的输入副本绝对路径。读取文件前先确认建模师已保存工作副本、退出编辑模式并停止写入。以下代码片段在同一会话顺序执行。

```powershell
$info = & $ctl --jobs-dir $jobs retopo inspect $src | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or !$info.ok) { throw '输入检查未通过' }
$s = $info.data.state
$s | ConvertTo-Json -Depth 10
```

| 读到的状态 | 处置 |
|---|---|
| revision 为 0，提示未开始 | 从 `meshes` 读网格名、面数、共用和修改器信息，核对总数 `mesh_count` 和单位 `metres_per_unit`，再查世界变换和材质。此时尚未检查布线好坏。 |
| source_changed 为真，原件、场景或图层不符 | 找回匹配的源与手调副本，停止对旧编号的操作。不要直接 adopt。 |
| stale 为真且来源无变化 | 比对真实手调，确定要接收谁的改动。单独提交 adopt，重新读回。只动点位保留标记，点序或连接变更会清空标记和段数，按实物重新定位。接收成为新的退回基线。 |
| visible 是 source 或活动对象不对 | 先用 show 切回 candidate，确认 view 中候选实际可见且活动。必要时在独立窗口恢复。 |
| 当前候选正常 | 读 marks 的完整列表和 counts。selection 是临时选区，first 只列前 12 个，不能据此决定修哪里。 |

**看图。** 在工作版本有效后使用下列单件控制笼视图。没有工作台状态时可改为已核实的网格名。可选 angle、front、top。橙色是坏区，绿色是保护面，蓝紫色是锁边。标记总数包含背面，遮挡时换角度。脚本输出 RTVIEW 摘要，亲眼看生成图再决定。只看当前物体控制笼，不评估其他物体、材质或修改器。上限为 40 万面角、25 万点、50 万边。被拒绝时分件或用项目预览工具审看。

```powershell
& $bl @offline $src -P "$skill/scripts/view.py" -- $s.candidate "$out/before.png" angle
```

**只修已确认的坏区。** 两个三角形须共边、走向合适，合并不能跨越保护、主线、锁边、锐边或材质缝。逐条查跨接缝、薄层和受影响的面角 UV。若没有能安全配对的相邻面，改走局部重铺；不要扩大全件重算。下面只用于已经标好且无需接收新手调的工作稿。

```powershell
if ($s.stale -or $s.source_changed -or $s.visible -ne 'candidate' -or
    !$s.view.candidate -or $s.view.active -ne $s.candidate -or !$s.counts.bad) { throw '先核对来源、候选和坏区' }
$req = Join-Path $out 'local.json'
$dst = Join-Path $out 'repaired.blend'
$doc = @{actions=@(@{action='repair';expected=$s.token})}
$doc | ConvertTo-Json -Depth 8 | Out-File -LiteralPath $req -Encoding utf8NoBOM -NoClobber
$r = & $ctl --jobs-dir $jobs retopo run $src --expected-sha256 $info.data.input_sha256 --request $req --output $dst | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or !$r.ok -or !$r.data.reopened) { throw "返修中止 $($r.error)" }
$after = & $ctl --jobs-dir $jobs retopo inspect $dst | ConvertFrom-Json
if (!$after.ok -or $after.data.input_sha256 -ne $r.data.sha256 -or $after.data.state.stale) { throw '重开状态不符' }
$after.data.state.last
& $bl @offline $dst -P "$skill/scripts/view.py" -- $after.data.state.candidate "$out/after.png" angle
& $bl @offline -P "$skill/scripts/compare_repair.py" -- $src $dst
```

最后一条只对比同一工作台一次局部合并前后的工程。[复核脚本](../scripts/compare_repair.py)检查点位、区外与面角数据。另查残余坏区、原图和实际材质节点；返回成功也要看图。独立重开后若要调整别处，使用新的摘要和新目标。发生文件或状态过期时，先找出差异，禁止自动换签重放。

## 自己设计请求

顶层只放 `actions`，1 至 80 步，UTF-8 JSON。每步使用 `action` 和对应字段。文件指纹保护整批，状态 token 只绑定该步开始时的状态。前步已改状态时，先拆批重读或用同批顺序语义，不能把原 token 粘到每一步。

| 操作 | 参数和效果 |
|---|---|
| start | object 为原物体名。单场景本地可见可选的静态网格，正向变换，无父级、动画、约束或形态键。新建独立候选，重新开始会切换当前历史。 |
| show | which 选 source 或 candidate，display 选 solid、overlay 或 wire。只切换检查视图。 |
| mark | kind 选 protect、bad（面号）或 guide、locked、dense（边号）。mode 选 add、remove、replace、clear。除清空外提供零起始整数数组 ids，基于当前候选。 |
| select | kind 同上，回选并验证实际位置。 |
| generate | policy 选 guided、zones、free。普通生成只接受静态无修改器网格。已有坏区先返修。生成的是几何草稿，原有外观数据留在上版。 |
| ring | segments 为整数目标段数，diameter_mm 是外径增量，单位毫米。规则独立件可带一个表面细分，见[选路](layout.md)。 |
| repair | 仅合并可安全配对的已标三角，要求无修改器、最多 25 万面。不能用来填洞、消除自交或改任意极点。 |
| patch_preview | 走 `retopo preview`，可先建档、标记。只读比较，见[参数与实跑](patch.md)。 |
| patch_apply | 走 `retopo run`。保留预览参数，加入 `token` 和整数 `choice`。重新核对范围并接收新候选。 |
| adopt | 确认过的手调成为新基线。原件变化、候选被替换或新共用网格先另行保护与核对。 |
| back | 退回上一步。历史最多 24 步，不能跨过接收手调的基线。 |
| inspect | 读状态。单独检查优先直接用 retopo inspect。 |

## 可复跑的小样

`$src` 在本段专指本机生成的 Sleeve.blend。为每个试验选一个尚未使用的文件名。输入或物体一变，示例面号和边号就失效。

```powershell
$src = Join-Path $kit 'Sleeve.blend'
$key = (Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash
$demo = & $ctl --jobs-dir $jobs retopo inspect $src | ConvertFrom-Json
if ($LASTEXITCODE -or !$demo.ok -or $demo.data.input_sha256 -ne $key) { throw '练习件检查失败或文件已变化' }
& $ctl --jobs-dir $jobs retopo run $src --expected-sha256 $demo.data.input_sha256 --request "$skill/assets/examples/ring.json" --output "$out/sleeve48.blend"
if ($LASTEXITCODE) { throw '换段失败，检查练习件与输出路径' }
```

- [换段](../assets/examples/ring.json)对新件开始，32 段变 48 段，外径 40 → 42 毫米，内孔控制径仍为 26 毫米，共 8 圈、384 张四边。检查圆角邻圈的坡度和孔壁。
- 把请求换成[引导](../assets/examples/guided.json)，仍从同一原件独立开始。加密沿对边传播，拆 8 条边，输出 265 面，留下保护区 2 张三角。它们是待处理冲突，不能据此认定达到全四边交付。
- [冲突](../assets/examples/conflict.json)把加密种子放在保护面上，预期拒绝并且不产生目标文件。先查面区范围再换起点，不能清掉保护换成功。
- [标记与配对](../assets/examples/repair.json)只去掉一条对角，510 张区外面不变。在这个新结果上重新 inspect 后运行[显示与退回](../assets/examples/review.json)，应恢复两张待修面。该练习在单批内完成建档和返修，不适用要求已有前态的两工程复核脚本。

## 分清孔径和可通过的直径

工作台换段会在新网格上启用二级细分，原件没有细分也一样。控制点处的直径决定改型基准。钻杆实际能否穿过，还取决于边的弦高、细分和配合件。用[尺寸脚本](../scripts/measure_ring.py)复测刚才的换段样例。

```powershell
$piece = Join-Path $out 'sleeve48.blend'
$result = & $ctl --jobs-dir $jobs retopo inspect $piece | ConvertFrom-Json
if (!$result.ok -or $result.data.state.stale -or $result.data.state.source_changed) { throw '先核实当前版本' }
& $bl @offline $src -P "$skill/scripts/measure_ring.py" -- Sleeve
& $bl @offline $piece -P "$skill/scripts/measure_ring.py" -- $result.data.state.candidate
```

读 RING08 后的结果。control 表示控制笼，viewport 表示当前视口求值网格。细分设置 configured_levels 和实际 viewport_levels 不同时，先查显示开关与场景简化上限。outer_mm 与 bore_vertices_mm 取顶点距轴的最大和最小值各乘二。axial_passage_mm 取整张三角化表面到轴的最短距离乘二，表示固定轴线下可通过的直圆柱直径上限。实际配合要留余量。

| 单位为毫米 | 外径 | 内圈顶点直径 | 同轴通径 |
|---|---:|---:|---:|
| 原件 32 段 | 40.0000 | 26.0000 | 25.8748 |
| 48 段控制笼 | 42.0000 | 26.0000 | 25.9443 |
| 48 段视口二级细分 | 41.8802 | 25.9258 | 25.9224 |

仅适用于可见、闭合、无分支、等段的独立规则套筒，使用工程比例换算毫米。控制网格上限 25 万点和 50 万面，预估细分面数不超过 180 万。轴线存疑、非均匀缩放或结构不适合时回到[截面检查](layout.md)。多件套合、偏心、倒角干涉、渲染和运动需要单独检查。若要求的是细分后的孔径，控制笼合格仍应继续修正。

## 交给建模师

需要独立交互窗口时，运行 `& $ctl --jobs-dir $jobs retopo open $src`。退出后命令才返回，新副本在 `$jobs/retopology/sessions`，以 `data.copy` 为准。侧栏“重拓扑”可切换原件和候选、叠线。编辑模式选面标保护区或坏区，选边标主线、锁边和加密，回选确认。回物体模式后执行生成、改径、返修或接续。手调后保存工作副本，再交接。已有工作台工程仅用普通 Blender 打开可看网格，面板随工作台入口临时加载。
