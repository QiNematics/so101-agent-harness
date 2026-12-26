# 近处补录 30 段

第 3 次成功率测试里，两次失败都是离底座近、离盒子远的绿球。以前的录像在这一带少一些，但“录得少”是不是原因，还没有证明。这次补录和后面的对比就是用来检验它的。

## 录什么

- 2026-12-26 已录完，30 段都能用。19 个摆法，三种颜色各 10 段，都从起始姿势开始。
- “右下角”12 段（x 24 到 34.5，y -1 到 4.5），它靠盒子一侧的邻近区域 18 段（y 4.5 到 8.5）。单位 cm，x 是离底座的方向，y 是往盒子的方向。
- 夹爪停放的地方不放球。
- 6 段留出，不参加训练。
- 做法：先抬高，到球的正上方再直着放低，手指不要先碰到球。太早放低时程序会提醒，要不要重录由人决定。

## 改位置

只改 `scripts/recording/near/areas.json`，再运行：

```bash
~/miniforge3/envs/lerobot071/bin/python scripts/recording/near/make_near_plan.py --again
```

开始录以后，程序会拒绝重做计划。

## 录制

手臂会动，由 Qi 决定哪天录、自己启动。先录 5 段，自动停下，检查过再录其余的。

- 前 5 段：`bash scripts/recording/near/record_near.sh`
- 检查以后：`bash scripts/recording/near/record_near.sh checked`

按键和上次补录一样，见 `~/three_balls/补录说明.md`。新素材存在 `~/three_balls/data/so101_three_balls_near`，不写进以前的数据集。

## 新旧模型对比

规则写在 `scripts/recording/near/compare_rules.py`，摆法在 `plan_compare.json`，看到结果以后都不能改。

- 48 对，96 次：补录范围里 36 对，别处 12 对。同一个摆法新旧各试一次，谁先谁后已经随机定好。
- 第一次合拢就夹住并且放进盒子才算成功，叫人算失败。
- 有用：补录范围里新模型明显赢得多（单边 p < 0.05）。
- 别处净多失败 3 次或更多，就不换模型。这只是警报，没有响不等于证明了没有变差。
- 局限：如果成功率真的从 76% 升到 95%，36 对大约有六成机会能证明；升到 90%，不到四成。

运行对比的程序还没有写，等有了新模型再做。

## 训练 act_marked_near

程序在 `scripts/training/near/`，`bash scripts/training/near/train_near.sh 检查 | 开始 | 进度 | 停止`。

- 素材：以前的 145 段和 40 段，加近处 30 段；以前的留出段照旧，近处的 6 段也留出。
- 选项和 act_marked_v2 一样：ACT，10 万步，每次 8 帧。每一帧新素材被抽到的次数也和 v2 一样多。所以旧素材占的份额变小，这是和 v2 除素材以外唯一的差别。
- 选检查点：用以前的画面和以前的规则，和 v2 第 10 万步比。近处留出的 6 段不参加选择，只在选好以后看手伸得是否还太远。6 段太少，只能看方向。
- 新模型在 `~/three_balls/train/act_marked_near`，结果在 `~/three_balls/check_marked_near`。旧模型不动。
