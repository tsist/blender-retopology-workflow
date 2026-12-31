# Blender 重拓扑工作台

[English](README.en.md) · [下载 v1.0.0](https://github.com/tsist/blender-retopology-workflow/releases/tag/v1.0.0) · [操作手册](skills/blender-retopology/references/workbench.md) · [图解返修](skills/blender-retopology/references/atlas.md) · [GPL-3.0-or-later](LICENSE)

在 Blender 里按区域保护原有布线、调整圆环段数、接续手改，也可以让角色母模贴合新表面。手工操作用侧栏，批量任务用命令行。配套的智能体技能提供选路、检查图和交接步骤。所有计算都在本机进行。

<img src="docs/workbench.png" width="760" alt="Blender 中文侧栏中的重拓扑工作台和角色贴合面板。套筒的八圈网格已联动重排为 48 段。">

图中套筒由仓库脚本生成。将外径从 40 毫米增至 42 毫米，32 段改为 48 段，得到 384 个四边面。内圈控制点直径仍为 26 毫米，二级细分后的实际同轴通径约为 25.922 毫米。[查看量测方法](skills/blender-retopology/references/workbench.md#分清孔径和可通过的直径)

## 选区重铺 · 1.3.0 开发版

Agent 用 `retopo inspect` 读取网格清单，通过 `retopo preview` 比较整圈侧壁或平面过渡。可以指定目标排距或排数，让极点尽量远离高光带。核准范围后用原参数、预览令牌和方案号另存副本。在 Blender 中也可从编辑模式面选区进入预览。[按示例试做](skills/blender-retopology/references/patch.md)

需要移环并保留旧二级细分轮廓时用 `rim_fit`。接收时检查实际细分三角面和双向距离上界，允许固定连接的移点。原 `rim` 仅重铺控制笼，`faceted` 处理扭曲槽壁。三者控制面默认公差为 0.01 毫米，只能收紧。[轮廓、可编辑性及实物复验](skills/blender-retopology/references/contours.md)

下方下载仍为已发布的 1.0.0。试用新功能请从当前源码运行或构建插件。

## 机械件游戏低模与 LOD 试验

完整源码另附 [V7](tools/blenderctl/retopo_v7.ps1) 和 [V7R](tools/blenderctl/retopo_v7r.ps1)。这两个入口独立运行，不在普通侧栏 ZIP 或 v1.0.0 下载中。出现安装件上的局部坏面请先用选区重铺。对新机械件，先按图纸或可信截面确定壁厚、孔槽与配合，再决定是否试生成。

- V7 从闭合二进制 STL 或限定格式的 PLY 试建可编辑母版和三档运行网。28 件回归全部生成，**全项通过 0/28，新盲件 0/3**。生成成功只表示可以继续检查。
- V7R 针对圆孔等幅改型后的同步。主件改量从 81/96 提高到 96/96，加密壁厚仍只满足 75/96。另四件只做了对照，没有重做全量或独立盲测。续改使用生成时的版本与完整源码。
- [选用、运行、Tripo 同件对比及失败后的替代方案](skills/blender-retopology/references/game-lod.md) · [整件预算与验证](skills/blender-retopology/references/whole-mesh.md)

设置 `BLENDER_EXE` 后在仓库根目录使用 PowerShell 7 检查宿主。以下最后一条用临时生成的盒子试跑两版，检查改型、重开、撤回和 GLB。它只测接口，不检验工业减面。

```powershell
& ./tools/blenderctl/retopo_v7.ps1 -CheckHost
& ./tools/blenderctl/retopo_v7r.ps1 -CheckHost
$py = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
& $py -I -B -X utf8 tests/game_lod_smoke.py --blender $env:BLENDER_EXE
```

## 选哪个包

**要用本次技能和 V7/V7R，请取当前完整源码。** 技能位于 [skills/blender-retopology](skills/blender-retopology/SKILL.md)，单独复制技能不能替代运行代码。下面的下载表仅供使用旧版 v1.0.0。

| 需要做什么 | 从 GitHub 下载 | 如何使用 |
|---|---|---|
| 在 Blender 里直接操作 | [双面板插件](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/retopology_workflow-1.0.0.zip) | 不解压，在偏好设置中选择「从磁盘安装」 |
| 跑样例、批处理或给智能体配齐工具 | [Windows x64 完整工具包](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/blender-retopology-workflow-1.0.0-windows-x64.zip) | 解压至可写目录，内含源码、技能和两个已编译的计算库 |
| 已有工具，只单独安装技能 | [blender-retopology 技能](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/blender-retopology-skill-1.0.0.zip) | 解压到智能体的技能目录，保留 `blender-retopology/SKILL.md` 层级 |

[核对三个压缩包的 SHA-256](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/SHA256SUMS.txt)。只有双面板插件 ZIP 可直接交给 Blender 安装。完整工具包可用命令打开临时双面板窗口，永久安装请另取插件 ZIP。GitHub 自动提供的源码包不含编译库。

## 在 Blender 中使用

1. 已在 Windows x64 的 Blender 5.3.0 验证。打开「编辑 → 偏好设置 → 插件」，在右上角菜单选「从磁盘安装」，选择 `retopology_workflow-1.0.0.zip`，确认已启用。
2. 打开可信的工作副本，选中一个本地静态网格。在三维视图按 **N**，切到 **重拓扑**，点击「从活动网格开始」。用「原件」「候选」和「叠线」对照。
3. 在编辑模式中选面标保护区或坏区，选边标主线、锁边或加密。回物体模式生成候选或重做坏区。规则独立套筒可联动调整所有圆环。手动编辑后先核对改动，再点「接续手改」。
4. 角色任务使用同页的「角色贴合」。先在母模上设保护点，检查表面对应，再预览和接收。眼口、指缝和服装分层要贴近检查。[角色操作与限制](skills/blender-retopology/references/character.md)

## 命令行快速练习

使用 **PowerShell 7**，在完整工具包或仓库根目录执行。命令行核对 Windows x64 版 Blender 5.3.0 的可执行文件及构建 `02f0899d78e3`，使用随附 Python 3.13 和 NumPy 2.3.4。若安装在其他位置，请先调整第一行。无需 pip 安装。

```powershell
$env:BLENDER_EXE = Join-Path $env:ProgramFiles 'Blender Foundation/Blender 5.3/blender.exe'
$env:RETOPO_ROOT = $PWD.Path
$ctl = Join-Path $PWD 'blenderctl.ps1'
& $ctl discover --summary
$demo = & $ctl examples | ConvertFrom-Json
if ($LASTEXITCODE -or !$demo.ok) { throw '未能生成练习件' }
$src = $demo.data.Sleeve.path
$info = & $ctl retopo inspect $src | ConvertFrom-Json
if ($LASTEXITCODE -or !$info.ok) { throw '无法读取练习件' }
$out = Join-Path $PWD ('work/trial-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
$req = Join-Path $PWD 'skills/blender-retopology/assets/examples/ring.json'
$result = & $ctl retopo run $src --expected-sha256 $info.data.input_sha256 --request $req --output "$out/sleeve48.blend" | ConvertFrom-Json
if ($LASTEXITCODE -or !$result.data.reopened) { throw "换段失败 $($result.error.message)" }
$result.data.output
```

打开输出文件检查 48 段圆环。也可以用 `& $ctl retopo open $result.data.output` 在新窗口载入双面板，另存的副本路径在关闭窗口后返回。`examples` 在 `tools/blenderctl/retopo_runtime` 下创建套筒和角色校准件，已有文件会保留。示例编号仅适合未改动的练习件。

### 智能体接入

把技能 ZIP 解压到受支持的技能目录，例如 Codex 的 `~/.codex/skills/`。保留完整工具包，在智能体进程中设置 `RETOPO_ROOT` 指向含 `blenderctl.ps1` 的目录，`BLENDER_EXE` 指向 Blender。需要使用单独安装的技能脚本时将 `RETOPO_SKILL` 设为含 `SKILL.md` 的目录。启动新会话后可尝试以下请求。

> 使用 $blender-retopology 检查练习套筒，把段数改到 48，外径增加 2 毫米，复测细分后的通径，另存副本。

### 开发版 21 个动作与边界

| 入口 | 操作 | 说明 |
|---|---|---|
| `retopo` | start、show、mark、select、generate、ring、repair、patch_preview、patch_apply、adopt、back、inspect | [读状态，按顺序执行 actions 数组](skills/blender-retopology/references/workbench.md) |
| `retopo-person` | inspect、fit、refit、loft | [保序贴合、局部回贴或截面铺环，单项请求](skills/blender-retopology/references/character.md) |
| `retopo-queue` | init、run、status、cancel | [逐件运行、取消和恢复](skills/blender-retopology/references/handoff.md) |
| `retopo-appearance` | inspect | [只读核对材质与渲染 UV](skills/blender-retopology/references/handoff.md) |

- 用 `& $ctl discover --action retopo.repair` 查具体操作，用 `& $ctl retopo describe` 查看字段。全局选项放在入口名之前。`--blender` 优先于 `BLENDER_EXE`。包版本 1.3.0 与各模块沿用的接口版本分别显示。
- 只处理可信的本地副本。输入与工具放在同一盘。角色输入及请求使用仓库内绝对路径，队列的输入也要在仓库内。结果写到仓库 `work` 或 `runtime/audit` 下已有目录中的全新文件。日志和队列含本地数据，请勿公开。
- 恢复队列时沿用原 `--jobs-dir` 和队名。`run` 返回 3 表示仍有未完成件。`--retry` 只重试输入和程序未变化的失败件。修改源码、增减计算库或更换输入后请另建队列。手改过的输出会保留并报告冲突。
- 静态工作台通常仍渲染原件。高密度自动和局部路线输出纯几何，默认仅供视口检查。角色结果可渲染，场景中的其他草稿也可能同时出图。出片前要检查可见性、形变、材质和 UV。外观检查不烘焙、不迁移贴图。

## 从源码构建和验证

插件可直接用 Python 3.13 构建。队列中只有 `auto` 路线依赖两个原生库。使用完整工具包可跳过编译。从源码构建它们需要 Windows x64、Visual Studio C++ x64 工具和 Windows SDK，在未编译过的源码目录运行一次。

```powershell
$py = Join-Path (Split-Path $env:BLENDER_EXE) '5.3/python/bin/python.exe'
& $py -B -I -X utf8 scripts/build_extension.py
& ./scripts/build_native.ps1
& ./blenderctl.ps1 examples
& $env:BLENDER_EXE -b --factory-startup --offline-mode --disable-autoexec --python-exit-code 1 -P tests/patch_regression.py
& $py -B -I -X utf8 tests/extension_smoke.py --blender $env:BLENDER_EXE --zip dist/retopology_workflow-1.3.0.zip --fixtures tools/blenderctl/retopo_runtime
& $py -B -I -X utf8 tests/cli_smoke.py --blender $env:BLENDER_EXE
& $py -B -I -X utf8 tests/queue_smoke.py --blender $env:BLENDER_EXE
& $py -B -I -X utf8 tests/appearance_smoke.py --blender $env:BLENDER_EXE
```

在已构建原生库且跟踪文件无改动的 Git 仓库中，运行 `& $py -B -I -X utf8 scripts/package_release.py` 可生成三个发行包及校验清单，输出到新的 `dist/v1.3.0`。打包范围限于仓库跟踪的源码、文档、演示图及指定计算库。

[版本记录](CHANGELOG.md) · [作者与素材来源](NOTICE.md) · [许可全文](LICENSE)
