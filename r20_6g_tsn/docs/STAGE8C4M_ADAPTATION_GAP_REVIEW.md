# Adaptation gap审查

|控制器|OT|SLA excess|SLA满足比例|worst-flow miss|availability excess|
|---|---:|---:|---:|---:|---:|
|C0|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C1|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C2W|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|C2E|86.8342%|4.2431%|68.8889%|31.0325%|0.0966%|
|H|86.9273%|15.7509%|55.7407%|69.3322%|0.0539%|


主结果：AG/RAG/注册参考AH全部0，ALR0。保留signed方向，不把负效应裁掉。
五终点：OT/SLA满足增加，excess/worst/time-excess减少为好。
H对照保留VQ约束分配收益与availability代价，不能宣称全面优越。
同结构current-p参考不是全局最优上界。alpha*和adaptive action target未准入。
逐CRN向量效应见analysis.json comparisons；完整记录见runs与run_summary。
