# ABI保护：整数数位偏移预期修正与封存二进制完整预检

2026-10-11。v1一次编译成功，ABI getter在加载前报告long_digit_offset与错误预期不符，尚未调用writer、guard控制、完整编码或计时。原entry/build/failure和代码保留。错误在Python检查器：int.__basicsize__已是数位起始偏移，原预期又减4字节。官方CPython v3.10.20 PyLong_Type把tp_basicsize设为offsetof(PyLongObject, ob_digit)，tp_itemsize为sizeof(digit)。本机int.__basicsize__=24、int.__itemsize__=4、sys.int_info.sizeof_digit=4，支持直接比较24字节偏移。

来源：[CPython v3.10.20 longobject.c：PyLong_Type](https://github.com/python/cpython/blob/v3.10.20/Objects/longobject.c)。这证明字段含义，不冒称上游完整源码与Anaconda二进制身份已认证。

本登记只纠正主ABI预期及独立预期公式long_digit_offset=int.__basicsize__。17项检查一项不删，类型/长度/拒绝规则不变。旧失败独立收尾后，新协议/脚本绑定，复制并逐项核对旧已封存C/pyd及构建凭证，**不重新编译**。原pyd SHA256、-DMS_WIN64、编译期断言、17维只读getter和writer完全相同；build.json记录继承原编译1次、新编译0次及原构建来源，实际参数指向原构建目录，不冒充新编译。

原正确签名/17逐项错误/容器/bool/float/缺失/异常共23项，以及独立3项不同形状/顺序拒绝保留，模拟writer调用0。主、复核及六hook加载入口使用纠正后的保护。另通过ABIgetter实际签名与运行时/官方字段含义核对，才能进入writer。

27项类型/拒绝/深度原控制、22完整字段、末张量/metadata、六hook、超过128MiB的134217745字节非计时增长控制均保留。容量128MiB、reference50字节、builtin第三路径、7680/2305、active=1636/7680、5组三路径轮转及两个规模/双基线≤0.90门槛完全继承。原SHA前缀、full_fields、token及完整校验覆盖不改。主/复核各300秒、hook20秒、2GiB/64MiB保持。禁止恢复旧登记、调容量或门槛、重复性能测量。

通过仅提供构造器接入预检条件；同版本源身份、所有ABI域、资源耗尽失败域及真实solver收益仍不宣称成立。未接入原构造器；无研究前向/参数点/求解、训练、checkpoint语义读取、环境重放、新O或held-out语义开发访问，原G8、训练/窗口、8C-5/V3关闭。
