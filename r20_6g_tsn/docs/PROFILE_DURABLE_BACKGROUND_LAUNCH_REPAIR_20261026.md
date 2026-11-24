# 持久后台启动修复与无业务验证

## 问题

首次正式VQ条件增量运行的PID `29372`只在启动命令会话内短暂可见。该会话结束后进程消失，`results.json`、`failure.json`、检查点以及标准输出/错误输出均为空。运行器没有机会提交第一条原子重放，也没有经过Python异常处理。这是后台进程生命周期故障，不是业务门失败或成本超限。

由于没有原子检查点或暴露的端点，无法证明目标进程内部完全没有开始构造第一条轨迹，但不存在可供选择、调参或改门的结果。该次尝试登记为`ENGINEERING_LAUNCH_FAILURE_BEFORE_FIRST_ATOMIC_COMMIT__NO_SCIENTIFIC_RESULT`。

## 修复

新增Windows任务计划程序托管路径：

1. `start_persistent_python_task.ps1`注册并启动仅限当前任务的计划任务；
2. `jf_r20_persistent_task_wrapper_v1.py`作为受托管包装进程，记录包装PID、目标PID、模块和最终返回码，并把目标输出写入独立日志；
3. 目标进程不再依附发起命令的生命周期；
4. 计划任务只负责一次启动，完成后可删除，运行凭证保留在项目目录。

## 无业务验证

无业务探针运行15.322秒，每0.5秒原子更新一次心跳。启动计划任务的命令会话结束后，在新的独立命令会话中首次读到`RUNNING/heartbeat=26`，4秒后读到`COMPLETED/heartbeat=30`。心跳跨会话继续增长，目标返回码和计划任务最终结果均为0，标准输出和错误输出均为空。验证任务随后删除且确认不再存在。

判定：`PASS_SCHEDULED_TASK_DURABILITY__TARGET_SURVIVED_LAUNCH_SESSION_AND_COMPLETED`。

该验证访问业务端点0次、训练0次，正式VQ Stage 1没有重启。下一步若获继续执行授权，只能使用原协议、原哈希授权和原数据划分，通过该计划任务路径做工程恢复启动；不得改变门槛或把恢复算作第二次科学尝试。

## 证据

- [验证结果](../artifacts/jf_r20_durable_background_probe_v1/results.json)
- [包装状态](../artifacts/jf_r20_durable_background_probe_v1/wrapper_status.json)
- [最终心跳](../artifacts/jf_r20_durable_background_probe_v1/heartbeat.json)
- [启动脚本](../tools/start_persistent_python_task.ps1)
- [包装器](../research/jf_r20_persistent_task_wrapper_v1.py)

