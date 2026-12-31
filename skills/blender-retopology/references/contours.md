# 倒角高光与扭曲面带

先运行[工作台准备](workbench.md#确认版本)，用 [预览与接收](patch.md) 的同一份输入、前置动作和参数。先判断尺寸基准。未细分控制面、真实细分表面、渲染着色是三项不同的检查。新模式均显式指定，默认 0.01 mm，可收紧。不能用旧评估稿的宽容差重试。

## 只用全四边面控制网格和二级细分

用户限定纯控制笼时，禁用 `rim_fit` 的节点补偿和 `match_rim.py` 的静态表面。普通 `rim` 只提供初始布局。接收前要测实际二级细分。当前没有验证通过、能自动兼顾 0.01 mm 和平顺高光的纯笼解。超差时保留原件，报告具体截面与亮线变化，不能切回补偿版交付。

**先看原件能否修成同轴旋转面。** 仅限已建工作台、无修改器的原始候选和可由 `rim` 识别的完整平环。先核实顶环种子面号。脚本复用工作台环线识别，读取实际单位与轴向，只在后台副本上求值。

```powershell
& $bl @offline $src -P "$skill/scripts/check_rim_symmetry.py" -- $kit $seed
if ($LASTEXITCODE) { throw '圆台基准检查未完成' }
```

`RIM_SYMMETRY` 给出绕原轴完全旋转对称时的双向面距下界估计。取原细分面上一点绕轴转动，若目标面旋转不变且与原面双向距离至多为 ε，转后点到原面的距离就至多为 2ε。脚本在上肩取样，对最强反例用双精度遍历原件全部三角面复核。下界明显大于公差时，保留必要的非圆起伏，避免直接整圆。数值小只能说明暂未发现冲突，不能担保可行，也不能据此否定非对称四边网格。

**先核对输入和控制面预算。** 比较原始输入、当前工作稿和候选的未细分面数，注明三角面、四边面与各区占比。按功能和修改需要布置主环、支撑线和过渡。先查整件和局部真实控制线框，再看同机位细分与条光，实际试移一圈并恢复。只与更密的中间稿相比，不能证明已经易于编辑。

按约定的几何基准测量。原始网格和旧稿细分面分别核对，不要把三角面细分产生的波纹当作设计要求。用未参与调形的角度复查高光，区分分叉、断斑、裁切与采样变化。主带缺失或越界时须回看完整画面。

**用真实截面筛掉不合格候选。** 在隔离的白模试验工程中保留一份同位置、无修改器的原始控制网作参照，活动物体为独立新笼。指定 `$trial`、原件名 `$reference` 和原件顶环面号 `$seed`。只在无标记的静态件做下列诊断。按原件实际尺寸设置距顶面向下的正深度（毫米），覆盖直壁、转折、肩面、最靠近顶部且仍有完整内外圈的截面。保留原检查高度，在坡度变缓处加密。以下深度仅作示例。

```powershell
# 线轴座回归示例。$reference 取试验工程里隐藏的原控制件名称。
$depths = @('1.84','0.90','0.65','0.50','0.433013','0.32') + @(0..160 | ForEach-Object {
    (0.25 - $_ * 0.00125).ToString('F5',[cultureinfo]::InvariantCulture)
})
& $bl @offline $trial -P "$skill/scripts/check_pure_rim.py" -- $kit $reference $seed --corners @depths
if ($LASTEXITCODE) { throw '纯笼截面检查未完成，核对原件、轴线、可见性和截面范围' }
```

- 每行 `PURE_SECTION` 为一圈 8192 个方位。用双精度计算三角面与水平截面的交线。加 `--corners` 将双方截面折点与对侧方位一起复核，遇断环、遮挡、多重交点或非单值截面就停。用 `corners.diameter_mm` 与角度插值余量一起比较，仍需在高度方向补测。分别读外侧和内孔的最大同角半径差、对径差、原件与新件的几何法向角均方根和相邻方位的法向跳变。对径按相反方向半径之和计算。脚本拦截多修改器、非四边面、非二级 Catmull-Clark、形态键及自定义法线。仅适用于同轴单孔、内外壁之间无其他遮挡的连续截面。缺圈时定位并记录缺失的轮廓，不能跳过再宣布合格。
- 截面诊断不替代双向面距。独立重开后分别对比新旧未细分面和新旧二级面。用真实三角划分，覆盖顶点、边中点和面内，反向也密采样。近水平肩面微小的高度差会放大为截面半径差。两项均验，记录峰值位置、抽样范围和公差，不能把抽测写成整件误差上界。
- 另查控制笼密度、区外改动、折痕、极点、绕向、自交、最窄通径和完整环线试移恢复。固定条光和机位，对照孔壁、肩面与直壁近景，法向波动和亮线都要看。任一约定未达标都不能接收。

## 允许节点补偿时保留可编辑环线和旧二级轮廓

**先决定哪一层要保形。** 允许保留几何节点且需要可编辑环线和当前二级细分轮廓时，代理用 `mode='rim_fit'`。仅需控制笼，准备另行设计细分形状时用 `rim`。只出静态高光副本才用后面的脚本。三种结果分别验收。

1. 先在上一步候选上确认圆心、孔径和轴向。种子放在**平坦顶环**，自动扩到外侧的一排倒角。也可显式给完整面号。检查 `selected_faces`、`rim_segments`（外壁、转折、孔口）和 `boundary_segments`。只接同心等分、单排倒角与完整平环。遇到局部保护、锐边、折痕、接缝、平滑分界、偏心或多层圆角，先重选或另行分区。保留原 UV、颜色、定制法线和权重，不能为通过检查清除它们。
2. `rim_fit` 仅用于无点组、无材质槽的静态白模，关闭场景简化。输入和新笼每件最多 125000 个面角。先确认新件没有修改器。排数只管平环，至少 5 排。外壁与孔口段数不改，转折圈对齐外壁，段数差留在平面。选 `bevel_rows` 时核对能否得到所需完整环线。
3. 预览复用 `rim` 的控制网格布局，`options[].profile` 为 `rim`。`max_sample_mm` 只量未细分双向采样。接收时仍提交 `rim_fit`，保留相同输入版本、标记和参数。控制笼或细分任一超限都停下。以下示例接续已有工作台，`$src` 和 `$seed` 均从当前文件核实。新件将 `start`、必要的 `mark` 放在动作数组前面，接收时一起重放。

```powershell
$key = (Get-FileHash -LiteralPath $src).Hash.ToLowerInvariant()
$op = @{action='patch_preview'; mode='rim_fit'; seed_face=$seed; rows=5; max_error_mm=0.01}
$doc = @{actions=@($op)}
$recipe = Join-Path $out 'fit-preview.json'
$doc | ConvertTo-Json -Depth 10 | Out-File -LiteralPath $recipe -Encoding utf8NoBOM -NoClobber
$r = & $ctl --jobs-dir $jobs retopo preview $src --expected-sha256 $key --request $recipe | ConvertFrom-Json
if ($LASTEXITCODE -or !$r.ok) { throw $r.error.message }
$p = $r.data.preview
$p | Select-Object selected,selected_faces,rim_segments,boundary_segments,fit_limit_mm
$p.options | Format-Table id,rows,bevel_rows,quads,near_poles,max_sample_mm,max_aspect
```

核完范围、极点、分排后按实际选择设置 `$choice`。不要从这份预览推断细分后已经达标。

```powershell
$choice = 0
$op.action = 'patch_apply'
$op.token = $p.token
$op.choice = $choice
$apply = Join-Path $out 'fit-apply.json'
$dest = Join-Path $out 'fitted.blend'
$doc | ConvertTo-Json -Depth 10 | Out-File -LiteralPath $apply -Encoding utf8NoBOM -NoClobber
$a = & $ctl --jobs-dir $jobs retopo run $src --expected-sha256 $key --request $apply --output $dest | ConvertFrom-Json
if ($LASTEXITCODE -or !$a.ok) { throw $a.error.message }
$s = $a.data.state
$fit = $s.last.fit
if (!$a.data.reopened -or $s.stale -or $s.source_changed -or !$fit -or $fit.level -ne 2 -or
    $fit.limit_mm -ne $op.max_error_mm -or $null -eq $fit.bound_mm -or $fit.bound_mm -gt $op.max_error_mm -or
    $s.last.option.max_sample_mm -gt $op.max_error_mm -or $s.last.unchanged -ne $p.outside) { throw '双层保形检查未通过' }
$s.last.editable_loops | ForEach-Object { $_.Count }
& $bl @offline $dest -P "$skill/scripts/check_rim_fit.py"
if ($LASTEXITCODE) { throw '重开、实际求值或移环复查未通过' }
```

### 验收与手改

- 以重铺前一步的二级细分为基准。旧件只在验收时使用。新四边笼先做二级细分，几何节点再从实时三角形重建细节。文件内另存局部坐标与采样面连接，最终表面沿用旧稿的二级采样连接。单独关闭节点会看到未补偿的四边笼细分，尺寸可能改变。只复制原始网格数据也会丢失保形效果。
- 对应三角面一致时，任意面内点的位移是三个顶点位移的加权平均。最大顶点位移 `fit.bound_mm` 因而约束整个双向表面。独立脚本直接读已求值的点和三角面，不读修饰法线判定误差。脚本还会在内存中逐圈移 0.05 mm、查响应和自交、恢复并检查对旧件的依赖。仅用于刚接收的候选，不改文件。小于该试移量的微型部件按实际行程另做试移。
- 对同心件另量最窄通径、内外壁同高度同方位半径与对径。沿周向比较侧壁、转折、倒角中段和肩面的条光。用随方位旋转的径向、切向和轴向计算法线相对平均方向的波动。着色沿相连柱壁和内收孔口延续，避开保护区。精确保形会保留原稿几何上的细小起伏。
- `state.last.editable_loops` 是从倒角外侧向顶面排列的有序控制点号。可移点、改环径或高度，完成后接收手改，并按新尺寸复验。初始误差上界不约束有意改形。新增、删除、重排顶点、改连接或切换细分级别之前，先退回未绑定稿再做。点数变化可能回退到普通细分，同点数改线也会破坏对应。请保留绑定数据。交给 UV、材质或导出时先在独立副本固化并重验实际表面，工作笼另留。

## 只交静态二级表面

若只需固定外观且不再改线，沿用旧稿的静态修正。该脚本只接受已建工作台上单个 `rim` 预览请求，沿用原细分点及三角划分，只改着色。源件需为无材质、UV、色层、点组和定制法线的白模。

```powershell
# $src 为已建工作台的上一步候选工程。$seed 为已复核的顶环种子面号。
$key = (Get-FileHash -LiteralPath $src).Hash.ToLowerInvariant()
$recipe = Join-Path $out 'rim-preview.json'
@{actions=@(@{action='patch_preview';mode='rim';seed_face=$seed;rows=5})} |
  ConvertTo-Json -Depth 8 | Out-File -LiteralPath $recipe -Encoding utf8NoBOM -NoClobber
$r = & $ctl --jobs-dir $jobs retopo preview $src --expected-sha256 $key --request $recipe | ConvertFrom-Json
if ($LASTEXITCODE -or !$r.ok) { throw $r.error.message }
$r.data.preview | Select-Object selected,rim_segments,boundary_segments,options
```

确认预览范围没有吞掉相邻台阶。固定原细分轮廓时继续执行下面一段。结果另存为新工程，打开时显示静态二级细分面，原细分参照物隐藏，同文件保留原工作台场景。重改尺寸后从控制笼重新生成。此结果已细分，不要再叠加一次。

```powershell
$surface = Join-Path $out 'matched-l2.blend'
& $bl @offline $src -P "$skill/scripts/match_rim.py" -- $kit $recipe $key $surface
if ($LASTEXITCODE -or !(Test-Path -LiteralPath $surface)) { throw '静态轮廓修正未完成' }
```

保存后在独立进程比较修正件和隐藏参照件的坐标与实际三角划分，再与原工作台临时求值的二级细分复核。对照条光时直接读这个静态网格的面角法线，避免再次细分或重算法线。轮廓不变不代表波纹已消失，要重新量全周角差并看近景。

## 曲壳槽壁等距分排超差

- 普通面带先用等距方案。若原四角不共面，先查 Blender 的 `mesh.loop_triangles`。直接把四边面传给通用三角化工具会选到不同的对角。双向采样必须比较同层、同一局部的真实三角表面。
- 需要两条完整可改主环时，对闭合单排四边面显式用 `$op = @{action='patch_preview';mode='faceted';faces=@($ids)}`。接到[预览示例](patch.md)的动作数组。省略 `size_mm`，固定三排主带。每格保留原面内折线，加两端过渡共 11 个四边面。面数有硬预算或只需去对角线时沿用原布线。尖折、细长面需要另看细分亮线。
- 确认 `editable_loop_sizes`，接收后读 `state.last.editable_loops` 的有序点号。每圈各试移一次再恢复，查是否全程穿过四价点、是否牵动边界。锐边两侧分别核对逐角 UV、定制法线、原顶点组和缝。密采样时对每个实际三角面做重心网格抽样，两方向均记录峰值。最终材质与细分表现仍需单独检查。

## 实物回归的适用边界

线轴座左右柱单独复测时，未补偿的二级细分面距约 0.10 mm。保形后每柱与重铺前二级细分的全部点和三角划分一致。相机后取景器和镜头卡口也通过，分别试过不同朝向、尺寸和排数。电钻两槽和台钳手柄仍按槽壁路线验未细分形状。带 UV、受保护环或多排圆角不属于上述圆台保形试验。不要套用样例面号、轴向或环数。
