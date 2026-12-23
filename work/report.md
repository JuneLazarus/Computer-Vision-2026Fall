# Computer Vision 2026 Fall Final Homework

Based on `FSC-147` dataset, ChatGPT was used to understand and plan the tasks
后续的测试过程中发现，数据集本身存在一些表述和标注问题，例如编号6856号图片中明显有16个目标物体却标注为15个

## task 1

### 推理与阈值敏感性

#### 文本提示规则
采用`FSC-147`数据集，该数据集每个数据都有对画面主体的描述，且均为单个名词或形容词加单个名词，主体明确，可不做预处理直接当prompt输入SAM3。但其他数据集要视情况而定，但一般要求是单个画面主体名词。

#### baseline选取
使用`FSC-147`数据集的val部分全部1286组数据进行baseline的选择
逐步缩小区间进行筛选，最终确定threshold0.21和nms0.16，共进行三轮，运行结果全部保存在`assets/basic_set/results`目录下
第一轮0.1-0.9/0.1-0.9，增量0.05
第二轮0.1-0.35/0.05-0.35，增量0.01
第三轮0.18-0.26/0.13-0.24，增量0.005
注意test输入必须为列表

### 失败模式归类

#### 多细小物体识别主体合并
测试数据集出现了MAE33.920，RMSE262.813的情况，意味着至少一组数据的预测误差超过了2000，在结果中进行定位到编号1123（提示词为`Markers`），误差和原图如下所示

|  | 预测结果 | 基准 |
| :-- | :-- | :-- |
| 数量 | 28 | 3701 |

![alt text](./assets/datasets/FSC147/images_384_VarV2/1123.jpg)
可以发现，图中拍摄了文具店货架，作为识别主体的马克笔在图中排布密度极大、且单只笔头仅包含几十个模糊像素点，显然识别准确率不会很高，且在进行nms和并时有极大概率将框选合并

#### 跨场景最优阈值不同一
在设定基础阈值为0.21的情况下，误差分布极其分散，计算得方差超过60000，观察测试结果发现高估样本数很少且误差绝对值比较小，大部分都是低估且误差值极大，除开上面的28/3701极端数据外外，还有0/37（15），0/182（96）,136/289（194）等误差较大的组别

#### 整体识别为额外物体

完成task2后进行了可视化对比，发现在多组测试中，`SAM3`都将多主体整体识别为了额外的物体，导致了高估
![3158](./assets/results/task2/comparison/3158.png)
![2908](./assets/results/task2/comparison/2908.png)

#### 表现较好的案例
![107](./assets/datasets/FSC147/images_384_VarV2/303.jpg)
![115](./assets/datasets/FSC147/images_384_VarV2/4875.jpg)
均为主体比较清晰的草莓

#### 一些猜测和思考
猜测可能是nms阈值设置过小导致密集物体合并的原因，或许需要针对此动态调整nms阈值，先看看vlm能否对此有所改善

### 测试集结果
从`FSC-147`的test部分1190组数据中挑选了200组固定为本研究的测试集，之前在验证集上筛选出的inference和nms阈值在该测试集上的表现如下表所示

| Confidence | NMS | MAE | RMSE | MAPE | Accuracy |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 0.210 | 0.160 | 33.920 | 262.813 | 20.78% | 10.00% |

单图平均推理时间0.237秒，峰值分配显存5.169GB，峰值预留显存7.838GB。由于采用的是缓存SAM3预测结果，在进行阈值筛选时的推理时间大幅降低，除去缓存读取和结果写入时间，测试共用时0.731s

## task 2
在进行task2前有一些想法，例如6.3Astra所表现出的能力真的还需要sfm来进行辅助吗，不过在真正进行实测之前一切都未可知

### 零样本评估-count

#### DeepSeek-V4.1-Flash-1214
解码参数 temperature = 0，其余为默认值

| MAE | RMSE | MAPE | Accuracy |
| --: | --: | --: | --: |
| 23.690 | 222.634 | 9.33% | 35.50% |

Model: deepseek-flash
Completed samples: 200/200
Average latency: 4.700s
Input tokens: 48328
Output tokens: 339812

完整数据可在`./assets/results/task2/deepseek-flash/count`下查看，首轮测试下200组数据总共花费￥1.43

![134](./assets/datasets/FSC147/images_384_VarV2/4286.jpg) 586/333，提示词`green peas`，排布极为密集的绿豌豆

第163组（即之前的文具店马克笔货架）依旧严重低估

#### GPT-6.3-Astra
解码参数 temperature = 1，其余为默认值

| MAE | RMSE | MAPE | Accuracy |
| --: | --: | --: | --: |
| 10.065 | 88.270 | 6.19% | 41.00% |

Model: gpt-6.3-astra
Completed samples: 200/200
Average latency: 11.784s
Input tokens: 51676
Output tokens: 68578

完整数据可在`./assets/results/task2/gpt-6.3-astra/count`下查看，首轮测试花费$3.16

![123](./assets/datasets/FSC147/images_384_VarV2/7174.jpg) 2/96，但检查发现该组数据数据集给出的prompt为`legos`，而gt统计的是图中两块lego积木的卡槽个数，这一案例的偏差来源于prompt的不准确性，应当作为离群值剔除
有此一例，我检查了对其他图片的描述，发现有的也不是很准确，但受到较大影响的似乎只有`SAM3`

![111](./assets/datasets/FSC147/images_384_VarV2/6649.jpg) 72/108，提示词`markers`，人工计数图片上下部分分别有96和12支，猜测误差源于图片较亮且白色笔盖分界不明显，密集排布下笔身被遮挡导致漏数

第163组 2460/3701，好于sfm和其他vlm，但仍有欠缺，考虑到这组的实际情况，我决定将其归为极端数据

### 零样本评估-detect

#### DeepSeek-V4.1-Flash-1214
解码参数 temperature = 1，其余为默认值

| MAE | RMSE | MAPE | Accuracy |
| --: | --: | --: | --: |
| 23.185 | 215.895 | 10.32% | 29.00% |

Model: deepseek-flash
Completed samples: 200/200
Average latency: 47.793s
Input tokens: 72534
Output tokens: 2127125

完整数据可在`./assets/results/task2/deepseek-flash/detect`下查看，首轮测试进行约1/4后意外断开，重跑完成后两轮共花费￥9.48

#### GPT-6.3-Astra
解码参数 temperature = 1，其余为默认值

| MAE | RMSE | MAPE | Accuracy |
| --: | --: | --: | --: |
| 13.530 | 129.758 | 6.29% | 41.50% |

Model: gpt-6.3-astra
Completed samples: 200/200
Average latency: 19.323s
Input tokens: 75482
Output tokens: 156910

完整数据可在`./assets/results/task2/gpt-6.3-astra/detect`下查看，首轮测试进行约1/4后意外断开，重跑完成后两轮共花费$6.88

### 总结与思考

就实验结果来看，仅进行计数似乎无法体现sfm对vlm的帮助，于是又进行了目标定位。这次试验可以看出，`SAM3`能比较精确地定位准但经常识别不出，`DeepSeek-Flash`能识别出物体但定位总是漂移。这下`GPT-6.3-Astra`的鞋底可惨了，其在没有接入agent和harness辅助的情况下能做到识别准确且定位极其精准，

## task 3

#### SAM3 + deepseek-flash
解码参数 temperature = 1，其余为默认值

| Model | MAE | RMSE | MAPE | Accuracy |
| :-- | --: | --: | --: | --: |
| deepseek-flash | 30.250 | 262.350 | 15.76% | 26.50% |

Completed: 200 / 200
Average latency: 2.340 s
Average steps: 1.985
Total input tokens: 1714459
Total output tokens: 9178
￥3.08

![96](./assets/results/task3/deepseek-flash/0.21_0.16/annotations/716.png)检出0个物体
![134](./assets/results/task3/deepseek-flash/0.21_0.16/annotations/4286.png)存在大量空缺
![163](./assets/results/task3/deepseek-flash/0.21_0.16/annotations/1123.png)与单SAM3出图比较显然经过了crop操作，但结果并不是很好，应该是nms拦截了


将nms阈值提高到0.4，置信度阈值保持不变，再进行一轮尝试

| Model | MAE | RMSE | MAPE | Accuracy |
| :-- | --: | --: | --: | --: |
| deepseek-flash | 30.440 | 262.054 | 17.13% | 29.50% |

Completed: 200 / 200
Average latency: 2.064 s
Average steps: 1.890
Total input tokens: 1748384
Total output tokens: 9264
￥2.80


直接拉到1，相当于关闭nms，再做一轮尝试

| Model | MAE | RMSE | MAPE | Accuracy |
| :-- | --: | --: | --: | --: |
| deepseek-flash | 30.350 | 256.061 | 17.76% | 27.50% |

Completed: 200 / 200
Average latency: 2.147 s
Average steps: 2.150
Total input tokens: 1907108
Total output tokens: 11171
￥2.90


## 视频主体理解时间空间一致性

python sfm_baseline.py
python visualize.py