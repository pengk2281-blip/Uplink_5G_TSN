<!-- ============================================================
     【文件标识】原论文全文提取稿（复现对象 / 唯一权威来源）
     ------------------------------------------------------------
     这是什么：本课题复现的**原论文**正文全文，由同目录 PDF 直接提取，
               未做任何改写、未加任何批注，请勿把它当作本项目的写作草稿。
     论文信息：Jian Zhao, Tao Wang, Haonan Tong, Nuocheng Yang,
               Changchuan Yin, Dusit Niyato,
               "A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN
               in Industrial Internet of Things Systems",
               IEEE Transactions on Cognitive Communications and
               Networking (TCCN), Vol. 12, 2026.
     来源 PDF：A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_
               Industrial_Internet_of_Things_Systems.pdf （同目录，3.8 MB）
     提取信息：全文 2559 行 / 83,636 字符 / 含 40 处 "Fig." 引用 /
               IEEE 版权页脚 "Authorized licensed use limited to:
               SOUTH CHINA UNIVERSITY OF TECHNOLOGY"（可据此校验完整性）。
     ⚠️ 不要与下面这份混淆：
       docs/design/legacy_5g/paper_manuscript_draft.md —— 这是**本项目自己的手稿草稿**（v4.x），
       不是原论文。两者内容不同，用途不同：
         · docs/literature/original_paper.md                        → 复现靶子（原论文说什么）
         · docs/design/legacy_5g/paper_manuscript_draft.md  → 自己的产出（我们写了什么）
     完整性自检：`wc -l docs/literature/original_paper.md` 应为 2559；若显著偏小说明提取不完整。
     ============================================================ -->

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

2339

A Joint Flow Scheduling Scheme for the Uplink of
5G-TSN in Industrial Internet of Things Systems

Jian Zhao , Student Member, IEEE, Tao Wang , Student Member, IEEE, Haonan Tong , Member, IEEE,
Nuocheng Yang , Student Member, IEEE, Changchuan Yin , Senior Member, IEEE,
and Dusit Niyato , Fellow, IEEE

i.e., 5G-TSN,

Abstract—As a crucial enabler for the wireless upgrade of
the industrial Internet of Things (IIoT), the integration of ﬁfth-
generation (5G) wireless network and the wired time-sensitive
is expected to support the
networking (TSN),
deterministic transmission of massive data ﬂows in IIoT systems.
Therefore, we focus on the design of a joint ﬂow scheduling
scheme for the uplink of 5G-TSN. Speciﬁcally, in the 5G part,
we propose a novel multiple conﬁgured grant (MCG) subframe
structure to efﬁciently exploit the available spectrum resources.
Meanwhile, in the TSN part, the age of synchronization (AoS)
indicator, which measures the freshness of each ﬂow arriving
at the transparent bridge connecting 5G and TSN, determines
which ﬂow should be injected into the TSN. Then, to support
massive device access, we formulate an optimization problem
to maximize the number of successfully transmitted ﬂows while
satisfying the quality of service requirements. To solve the non-
stationary and non-convex problem, we propose a cooperative
multi-agent proximal policy optimization (CMA-PPO) based ﬂow
scheduling scheme to determine the MCG conﬁguration with
cognitive information of ﬂows. The scheme can improve the
number of successfully transmitted ﬂows within the deadline
constraints. Extensive numerical simulations demonstrate that,
compared with benchmarks, the proposed scheme improves the
number of successfully transmitted ﬂows by up to 24.02% and
about two times compared with the benchmarks in the 5G-TSN
network.

Index Terms—5G-TSN, multiple

age
of synchronization, cooperative multi-agent proximal policy
optimization.

conﬁgure

grants,

Received 16 December 2024; revised 13 May 2025; accepted 20 June 2025.
Date of publication 25 June 2025; date of current version 29 December 2025.
This work was supported by the National Natural Science Foundation of
China under Grant 62471056, the National Key Research and Development
Program of China under Grant 2024YFE0200300, Beijing Natural Science
Foundation under Grant L223027,
in part by the 111 Project under
Grant B17007,
in part supported by the National Research Foundation,
Singapore and Infocomm Media Development Authority under its Future
Communications Research & Development Programme (FCP-NTU-RG-
2022-010 and FCP-ASTAR-TG-2022-003), Singapore Ministry of Education
(MOE) Tier 1 (RG87/22 and RG24/24), the NTU Centre for Computational
Technologies in Finance (NTU-CCTF), and the RIE2025 Industry Alignment
Fund - Industry Collaboration Projects (IAF-ICP) (Award I2301E0026),
administered by A*STAR, as well as in part supported by Alibaba Group
and NTU Singapore through Alibaba-NTU Global e-Sustainability CorpLab
(ANGEL). The associate editor coordinating the review of this article
and approving it for publication was L. B. Le. (Corresponding author:
Changchuan Yin.)

Jian Zhao, Tao Wang, Haonan Tong, Nuocheng Yang, and Changchuan Yin
are with the Beijing Laboratory of Advanced Information Network, and the
Beijing Key Laboratory of Network System Architecture and Convergence,
Beijing University of Posts and Telecommunications, Beijing 100876, China
(e-mail: zhaojian@bupt.edu.cn; taowang@bupt.edu.cn; hntong@bupt.edu.cn;
yangnuocheng@bupt.edu.cn; ccyin@bupt.edu.cn).

Dusit Niyato is with the College of Computing and Data Science, Nanyang

Technological University, Singapore 639798 (e-mail: dniyato@ntu.edu.sg).

Digital Object Identiﬁer 10.1109/TCCN.2025.3583193

I. INTRODUCTION

T HE INDUSTRIAL Internet of Things (IIoT) plays a cru-

cial role in the fourth industrial revolution, characterized
by the time-sensitive data transmission between numerous
industrial sensors/devices and decision-making controler [1].
To enable the deterministic transmission through both wired
and wireless networks [2], [3], the integrated ﬁfth-generation
(5G) and time-sensitive networking (TSN),
i.e., 5G-TSN,
has been proposed in the 3rd Generation Partnership Project
(3GPP) Release 16 (R16) [4], [5]. Furthermore, 3GPP R17
deﬁnes the 5G system as a transparent bridge, which facilitates
the ﬂow control at TSN ingress/egress ports by introducing
TSN translators (TTs) for the user and control planes [6].
The design of the transparent bridge simpliﬁes the architecture
of 5G-TSN and makes it feasible to implement. However,
TSN utilizes time-domain access, while 5G performs multiple
access in the time-frequency domain. This mismatch results in
different scheduling resolutions when ﬂows are injected from
5G into TSN [7]. Therefore, the deterministic transmission in
5G-TSN encounters substantial challenges, particularly in the
joint design of 5G access and TSN ﬂow forwarding, as well as
the constrained transmission resources within massive access
devices. To address these challenges, developing integrated 5G
multiple-access and TSN ﬂow forwarding protocols and an
efﬁcient resource management scheme is imperative.

Under the 5G-TSN framework, a suite of 3GPP tech-
nologies in [8], [9], [10], [11] have been instrumental
in
facilitating massive ultra-reliable and low-latency communi-
cations (mURLLC) for 5G. Speciﬁcally, the grant-free (GF)
technology is proposed as an innovative alternative to grant-
based (GB) access in Long Term Evolution (LTE) [8], which
achieves low-latency wireless access by eliminating the need
for scheduling requests. To further enhance transmission
reliability, 3GPP has proposed the K-repetition GF access
approach [9], which achieves reliable sequential transmission
by sending a predeﬁned number of consecutive replicas of
the same data ﬂow during successive time slots. In response
to severe ﬂow collisions caused by massive GF access, non-
orthogonal multiple access (NOMA) was integrated into GF
access, resulting in the GF-NOMA framework. GF-NOMA
framework is designed to reduce collisions during the uplink
massive access within 5G systems [10]. Based on GF-NOMA,
the multiple conﬁgured-grants (MCG) transmission has been
proposed in [11], adapting to varying scheduled resources’
starting time slot offsets caused by the casual uplinks ﬂows’

2332-7731 c(cid:2) 2025 IEEE. All rights reserved, including rights for text and data mining, and training of artiﬁcial intelligence
and similar technologies. Personal use is permitted, but republication/redistribution requires IEEE permission.
See https://www.ieee.org/publications/rights/index.html for more information.
Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2340

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

arrival time. MCG raises the MCG-GF-NOMA framework,
which further reduces the latency of ﬂows at each subframe.
The MCG-GF-NOMA framework is advantageous in reducing
collision events during the contention period for multiple
active devices and decreasing latency by providing multiple
start offset options. However, the MCG-GF-NOMA frame-
work merely works on the 5G side network and does not
guarantee latency in the TSN side network.

To ensure seamless time-sensitive data ﬂow transmission
across the entire 5G-TSN network, further enhancements of
TSN are imperative, particularly in the realm of TSN schedul-
ing. The dynamic nature of wireless channels introduces
uncertainty of 5G side transmission latency, complicating the
pre-conﬁguration of the gate control list (GCL) in TSN switch
equipped with the time-aware shaper (TAS) [12], [13]. To sat-
isfy the requirements of real-time seamless ﬂow injection from
5G to TSN without pre-conﬁgured information, TSN intro-
duced the cyclic queuing and forwarding (CQF) technique,
which implements ping-pong queues by cyclically alternating
the sending and receiving status on switch ports [14]. Since
the gate operations are executed repetitively, the injections
of multiple ﬂows into a single queue is feasible if the
queue’s capacity is not exceeded, making the temporal order of
ﬂows within the queue inconsequential. However, the lack of
effective jointly scheduling scheme of 5G-TSN network leads
to congestion in dynamic and high-load scenarios [15].

To solve the above issues, this paper aims to maximize
the number of successfully transmitted time-sensitive ﬂows by
introducing a joint ﬂow scheduling scheme in GB-Enhanced
MCG-GF-NOMA based 5G-TSN uplink framework. Our con-
tributions are summarized as follows:

1) The 5G-TSN framework design: We consider the deter-
ministic transmission across 5G-TSN with massive
device access. To efﬁciently exploit the available spec-
trum resource, we propose a novel MCG frame structure.
Furthermore, the age of synchronization (AoS) indicator
is utilized for the ﬂow injection from the base station
(BS) to the TSN. We then formulate a problem to
maximize the number of successfully transmitted ﬂows
constrained by the QoS requirements.

2) Multi-agent reinforcement learning with proximal policy
optimization: To address the formulated non-stationary
and non-convex problem, we ﬁrst propose a GB-
enhanced MCG-GF-NOMA framework. Then, we
utilize the cooperative multi-agent (CMA) reinforcement
learning (RL) algorithm to optimize the MCG conﬁgura-
tion of MCG-GF-NOMA framework based on cognitive
information of ﬂows. We adopt
the proximal policy
optimization (PPO) to learn the non-stationary environ-
ments, which enhances the accuracy of policy gradient
calculations and improves efﬁcient convergence.

3) Simulation evaluations for the priority of the proposed
framework: We conduct extensive simulations to com-
pare the proposed design with existing solutions. The
simulation results show that the proposed scheme can
improve the number of successfully transmitted ﬂows
by up to 24.02% and about two times, compared to
benchmarks.

The rest of this paper is organized as follows. Section II
overviews the related works and technical background of 5G-
TSN. The system model is deﬁned in Section III. Section IV
presents the AoS-enhanced ﬂow scheduling and problem
formulation. Section V explains the proposed CMA-PPO
approach. Section VI presents the simulation evaluations. And
ﬁnally, we conclude the paper in Section VII.

II. RELATED WORKS AND TECHNICAL
BACKGROUND OF 5G-TSN

In this section, we provide the related works and technical
background of 5G-TSN. First, we introduce the related open
literature about 5G-TSN and summarize the novelty of this
work from existing works. Then, we introduce the technical
background of the considered system model.

A. Related Works

To guarantee seamless time-sensitive data ﬂows’ transmis-
sion over a 5G-TSN network, existing studies have focused
on the design of scheduling schemes under the standards
of the 3GPP and TSN [16], [17], [18], [19], [20]. In [16],
the authors introduced a dynamic quality of service (QoS)
mapping scheme and an adaptive semi-persistent scheduling
(SPS) method for periodic data ﬂows. This method’s reliance
on prior ﬂow information of the periodic data ﬂows lim-
its its applicability across diverse scenarios. Especially, the
SPS method cannot be deployed for event-triggered ﬂows to
guarantee deterministic transmissions. To accommodate the
transmission needs of massive time-sensitive devices, a coop-
erative multi-agent double deep Q-network (CMA-DDQN) for
MCG-GF-NOMA was proposed to support mURLLC [17],
which only considered transmission within the 5G network.
Further research on the deployment of MCG-GF-NOMA in
the 5G-TSN network, as presented in [18], added the CQF
as a paradigm to support deterministic transmission. CQF can
realize deterministic ﬂow scheduling within 5G-TSN networks
without pre-conﬁgured information [19], [20]. The MCG-GF-
NOMA framework inefﬁciently utilizes spectrum resources
during the MCG conﬁguration, leading to low deterministic
transmission efﬁciency in the 5G network. Meanwhile, the
CQF can only guarantee the deterministic transmission in
TSN; the uncertain latency in the 5G side due to the dynamic
nature of wireless channels may indirectly affect the deter-
ministic transmission efﬁciency in TSN. An effective joint
scheduling scheme over 5G-TSN networks is urgently needed.
the key points of the
proposed joint scheduling scheme over 5G-TSN networks
can be summarized as: (1) GB-enhanced MCG-GF-NOMA
framework: The IIoT time-sensitive ﬂows’ deadlines were
deﬁned in the range from 1 ms to 5 ms [21], the deadline
range can only allow part of the time-sensitive ﬂows to
retransmit with GB access scheme in the 5G-TSN networks,
which can improve the reliability of transmission without
collisions caused by random access in 5G network [9].
We introduce a GB-enhanced MCG-GF-NOMA framework,
which can support GF-NOMA and GB-NOMA transmission
with an effective MCG pre-conﬁguration (including spectrum

With the present related works,

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2341

TABLE I
RELATED WORKS COMPARISON NOTE: GREEN SQUARES (cid:2) INDICATE THE LIMITATIONS OF THE
WORKS AND BLUE STARS (cid:3) HIGHLIGHT THE ADVANTAGES OF THE WORKS

allocation, transmission repetition value settings of GF-NOMA
and GB-NOMA, and starting offset conﬁgurations). (2) AoS-
enhanced ﬂow scheduling: In the TSN, the authors in [22]
utilized centralized training with a decentralized execution
technique to manage ﬂow injection from the BS’s gateway
to the TSN with the 5G transmission feature. The per-stream
ﬁltering and policing (PSFP) is considered a key technique to
manage ﬂow injection from the BS’s gateway to the TSN, thus
integrating the 5G network with TSN. Furthermore, to support
broadband services,
the authors in [23] proposed an age-
of-information (AoI)-based ﬂow scheduling scheme in TSN,
which constructs an augmented logical topology according
to the service constraints without considering the subframe
structure design of supporting massive deterministic trans-
mission. Age metrics (AoI, AoS, etc.) are deﬁned to record
the time elapsed since the generation time, which provides
guidelines for future communication system design. Based on
these works, we adopt an AoS-enhanced ﬂow scheduling to
manage ﬂow injection with PSFP, thus enhancing the joint
scheduling scheme of the ﬂows over 5G-TSN. The comparison
of the related works is shown in Table I.

B. Technical Background

1) 5G NR Frame Structure: The 5G NR frame structure
is a highly adaptable and efﬁcient design that accommo-
dates the varied demands of 5G services, emphasizing low
latency and the ability to scale with different operational
the frame structure com-
requirements [17]. Speciﬁcally,
prises a 10-millisecond radio frame, further divided into ten
1-millisecond subframes. Each subframe is further divided into
2μ slots, where μ ∈ {0, 1, 2, 3, 4} denotes the numerology
factor. The slot duration can then be calculated as 1
2μ ms. Each
slot typically consists of 14 orthogonal frequency division
multiplexing (OFDM) symbols, whose period is deﬁned as a
transmission time interval (TTI), with each symbol duration
2μ×14 ms. As a result of changes in the variable
represented as
numerology factor μ, the number of TTIs (5G slots) may
also vary. For instance, a larger numerology factor results
in shorter symbol durations,
thus shortening the TTI and
enabling support for low-latency services. To further reduce
the transmission latency, 5G NR introduced the concept of
mini-slots, whose TTI spans just 2, 4, or 7 OFDM symbols,

1

Fig. 1. An example of contention transmission unit (CTU).

2μ ms to

instead of 14 symbols for a typical slot, thus reducing the
Nsymbol
TTI from 1
2μ×14 ms, where Nsymbol denotes the
number of symbols within a mini-slot [24]. For example, when
μ = 2 and Nsymbol = 7, the TTI is equal to 125 μs. This
feature is essential for meeting strict latency requirements
of speciﬁc applications, such as autonomous driving and
industrial automation.

2) MCG-GF-NOMA: GF technology has been introduced
to address the latency challenges of time-sensitive 5G wireless
communication services. This technology permits uplink trans-
missions from devices to the BS in an “arrive-and-go” fashion,
bypassing the need for scheduling requests and resource grants
and thereby signiﬁcantly reducing transmission latency [10].
Considering the limited time-frequency resource units, the
simultaneous access and transmission for massive devices
is practically infeasible,
thus prolonging the transmission
latency. NOMA has been introduced to address the massive
transmission of low latency by leveraging the non-orthogonal
code domain resources to tackle this issue. As depicted in
Fig. 1, in the three-dimensional time-frequency-code domain,
the smallest transmission unit that devices compete for is
termed a contention transmission unit (CTU), which com-
prises a multiple access (MA) physical resource and an MA
signature [25]. Each MA physical resource spans a set of
time-frequency resource blocks (RBs). The MA signatures
represent a set of pilot sequences for channel estimation or
device activity detection and a codebook designed for robust
data transmission and interference mitigation. The mapping

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2342

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

pivotal in maintaining transmission latency within a predeﬁned
threshold. Furthermore, to optimize queue utilization within
the TSN network, especially for the seamless integration of
5G and TSN transmissions, the system incorporates the PSFP
mechanism [27]. One key problem during the integration of 5G
and TSN transmissions is that the latency in the 5G network
is not deterministic due to the nature of the dynamic channel
conditions. Before ﬂow injection, the BS acts as a TSN logical
gateway to re-encapsulate the ﬂows from 5G devices [19]. The
PSFP permits stream ﬁltering, policing, and enqueue decisions
through three components in order, i.e., the stream ﬁlters,
stream gates, and ﬂow meters. Stream ﬁlters classify ﬂows
into streams using a stream handle or the Priority Code Point
(PCP) in the virtual LAN (VLAN) tag, supported by ﬂow
classiﬁcation rules that combine ﬁelds such as MAC addresses,
VLAN ID, and priority to map each stream to a dedicated
stream gate. Stream gates regulate ﬂow enqueuing via an
open/closed state and an Internal Priority Value (IPV), where
open gates permit ﬂows to enter transmission queues aligned
with the current IPV, while closed gates discard ﬂows, with
both states and IPVs dynamically updated via a cyclic time-
based schedule. The ﬂow meters enforce trafﬁc speciﬁcations
by marking ﬂows as compliant or non-compliant and dropping
excess trafﬁc, while also enabling policed shaping through
priority adjustments. At the end of the PSFP process, the ﬂows
are enqueued in the transmission queues according to the IPV
of the traversed stream gate. The proposed AoS-enhanced ﬂow
scheduling manages the IPV of each ﬂow, thus deciding which
ﬂow can be injected into the TSN and forwarded with CQF.
PSFP serves as a preemptive measure to mitigate the risk of
overﬂow in CQF-based forwarding. It operates by managing
the data ﬂows before they are injected into the TSN network,
thereby enhancing the overall efﬁciency and reliability of the
transmission process [28].

III. SYSTEM MODEL

We consider a 5G-TSN network for the real-time trans-
mission of an IIoT system as shown in Fig. 2, where
event-triggered time-sensitive ﬂows are generated by M
devices, which are wirelessly transmitted to a BS, then injected
into the TSN, and ﬁnally forwarded to the destined receiver
through the wired TSN network. Meanwhile, we conﬁgure
the TSN slot size to match 5G for proper slot alignment,
as 5G URLLC features shorter mini-slots for effective TSN
integration [18], i.e., when μ = 2 and Nsymbol = 7, the
5G TTI is equal to 125 μs, we set TSN slot as 125 μs too.
Moreover, the set of 5G-TSN networks is considered to meet
the clock synchronization requirements of the BS, gateway,
and TSN switches [29]. The ﬂow generated by device m is
denoted as fm , which has a strict deadline T D
m . The GB-
enhanced MCG-GF-NOMA mechanism [11] is adopted for
the multiple access and data transmission, the schematic frame
structure of which is plotted on the bottom left of Fig. 2.
Then the BS injects the ﬂows into the TSN, where the ﬂows
are forwarded to the destined receiver based on the CQF
scheduling. The main variables of the system are summarized
in Table II. We represent the slot index as t ∈ {1, . . . , T}. The

Fig. 2.
from IIoT devices to the BS, then injected into the TSN.

Illustration of the integration of 5G and TSN, highlighting data ﬂows

between the pilot sequences and the codebook determines
which CTUs each device can utilize for random access.

Each pilot sequence l is uniquely paired with a speciﬁc
codebook, serving as the device’s signature. NOMA enables
multiple devices with distinct pilot sequences and codebooks
to transmit over the same RB, thereby increasing the num-
ber of accessible devices without expanding time-frequency
resources. We use NCTU = F × L to denote the number of
CTUs in each subframe, where F and L denote the number
of RBs in each subframe and the number of CTUs overlaid
in each RB, respectively. Despite the increased CTU number
brought by NOMA, under the GF-NOMA mechanism, access
collisions occur when multiple non-collaborative devices select
the same pilot sequence and the corresponding codebook, i.e.,
the same CTU. Thus, in the GF-NOMA transmission, we
classify the CTUs into three categories: a) idle: CTUs not
chosen by any device; b) singleton: CTUs chosen by only one
device; and c) collision: CTUs chosen by two or more devices.
Besides, as deﬁned in 3GPP Release 15, since subframe
is the smallest scheduling unit, a device conﬁgured with a
single CG must wait until the next subframe to transmit if
data arrives during the transmission of a subframe, which can
introduce additional latency for time-sensitive services [26].
To mitigate this issue, the MCG concept was proposed in
3GPP Release 16, enabling support for various start offsets
in resource allocation so as to reduce the latency caused by
waiting for the next subframe [11].

3) CQF-Based Forwarding and Per-Stream Filtering and
technology within the TSN
Policing: CQF is an integral
framework, primarily operational within network switches. For
each TSN gateway and switch, a total of eight queues are
designated, with two speciﬁcally conﬁgured as dual ping-
pong queues (denoted as Q6 and Q7 in Fig. 2). The switch
meticulously manages these queues in a cyclical manner,
orchestrating the en-queueing and de-queueing processes. This
ensures that data ﬂows enqueued in one time slot are promptly
dequeued in the subsequent time slot and concurrently received
by the downstream TSN switch. This cyclical mechanism is

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2343

TABLE II
SYSTEM NOTATION LIST

for

latency consumed by fm can be represented as
Dm = D 5G

m + D TSN
m ,

(1)

where D 5G
and the TSN side transmission latency, respectively.

m and D TSN

are the 5G side transmission latency

m

The AoS metric is applied in this paper to capture the
unpredictable latency of wireless transmission [30], which
measures the time elapsed since the generation time slot of a
ﬂow that has not arrived at the receiver. We use the index rm to
indicate whether fm has been received, with rm = 1 indicating
that fm is received, and rm = 0 otherwise. We denote the
generation slot index of fm as t g
m . Thus, the AoS (in the unit
of a slot duration) evolution of fm at slot t (t > t g
m ) can be
represented as

(cid:2)

gm (t) =

where gm (t g

m ) = 0.

gm (t − 1) + 1, rm = 0,
0,

otherwise,

(2)

Fig. 3.
NOMA framework.

Proposed subframe structure under the GB-enhanced MCG-GF-

A. GB-Enhanced MCG-GF-NOMA Subframe Structure
Design

As shown in Fig. 3, we consider μ = 2, i.e., the time slot
number of a subframe Tframe is 8. Each subframe consists
of 4 transmission CTU slots, 3 signaling slots, and a guard
band slot. Slots from 0 to 3 are deﬁned as CTUs, and
the following 3 slots are deﬁned as signaling slots, which
are used for the BS to transmit the ACK/NACK feedback
and control information for the devices. At the end of each
subframe, one slot is deﬁned as a guard band to prevent

the transmission ﬂows and signaling ﬂows from interfering
with each other’s transmission. The CTUs are deﬁned as
MCG CTU and reserved CTU, respectively. CGs have been
classiﬁed into 4 different types. The four subframe structures
are designed to transmit ﬂows generated before different start
offsets. In each CG, a start offset is deﬁned thus that the ﬂows
generated at the device can be transmitted in MCG CTUs
immediately in the next slot with “arrive-and-go” fashion.
Meanwhile, the reserved CTUs can retransmit the ﬂows that

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2344

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

are not successfully transmitted in the previous subframe, i.e.,
the reserved CTUs in the CG2, CG3, and CG4 can be used to
retransmit the ﬂows which are under the deadline constraint in
a GB manner. The ﬂow transmission cases can be summarized
as follows:

• Case 1: When the ﬂows are generated at the end of
the MCG CTUs, signaling slots, and guard band slot,
the ﬂows cannot be transmitted at the next CTU slot
immediately. All the ﬂows are postponed to the next
subframe for transmission. The ﬂows are transmitted from
the start of the next subframe’s MCG CTUs, i.e., the CG1
is implemented to transmit the ﬂows.

i

(τ ), N s

i (τ ), N r

i (τ ), N GB

(τ )}, where N CTU

• Case 2: When ﬂows are generated in the ﬁrst three slots
of the MCG CTU slots, the ﬂows are transmitted by the
CG2, CG3, and CG4 according to the generation order.
The MCG-GF-NOMA framework can signiﬁcantly decrease
the signaling overhead. Still, the reliability cannot be guar-
anteed for each CG during GF access (e.g., CG4 can only
transmit one repetition, the transmission fails when a collision
or decoding failure happens). Thus, we apply GB scheduling
to improve transmission reliability. When the ﬂow of device
m allocated to CGi
is not successfully transmitted, and the
then the ﬂow will be
deadline allows the retransmission,
retransmitted in the reserved CTUs with an allocated CGi . All
the subframes in the system have the same number of slots all
the time. Thus, for ease of presentation, we denote the i-th CG
conﬁguration information in the τ -th subframe by CGi (τ ) =
(τ ) is the
{N CTU
i
i
conﬁgured CTU number of i-th CG in the τ -th subframe,
i (τ ) is the conﬁgured start offset of the i-th CG in the τ -
N s
i (τ ) is the conﬁgured repetition slot number
th subframe, N r
of i-th CG in the τ -th subframe, and N GB
is the conﬁgured
GB repetition slot number of i-th CG in the τ -th subframe.
For each ﬂow, the transmission may have two stages: the GF-
NOMA and GB-NOMA transmission stages. When a ﬂow
m is generated, the ﬂow m is transmitted in the GF-NOMA
manner. The BS randomly chooses one CTU to access the
device m and transmit ﬂow m in this subframe. However, a
collision will occur when more than one device selects the
same CTU. If the ﬂow is not successfully transmitted, and the
deadline allows the retransmission, i.e., we consider T pre
m as
the theoretical TSN side latency of the ﬂow m, which can be
calculated by the hop number between the BS and receiver.
If (gm (t) + N GB
m , then the ﬂow m is
transmitted in the GB-NOMA manner, otherwise, the ﬂow m
is not retransmitted. The BS allocates the reserved CTU via
polling to each ﬂow for transmission by using GB-NOMA. In
particular, the GB-NOMA can avoid collisions occurred during
random access. The detail of the transmission procedure with
the GB-enhanced MCG-GF-NOMA framework is shown in
Algorithm 1.

)tslot + T pre

m ≤ T D

i

i

B. 5G Side Latency Model

For the 5G side transmission, each device has two ways
to transmit the ﬂow: (1) the device transmits the ﬂow in the
GF-NOMA manner with a certain CG; (2) if the transmission
fails in the GF-NOMA manner and does not exceed the

Algorithm 1 Transmission Procedure With the GB-Enhanced
MCG-GF-NOMA Framework in 5G Network

1: for m do
2:

Allocate the device m to CGi based on the generation
time of ﬂow m
The BS randomly chooses one CTU of CGi to transmit
ﬂow m
if Flow m is successfully transmitted then

Transmission procedure of ﬂow m ﬁnishes

else

if (gm (t) + N GB

i

)tslot + T pre

m ≤ T D

m then

The BS allocates the reserved CTU of CGi via
polling to transmit ﬂow m

else

Flow m is not retransmitted, and the transmission
procedure of ﬂow m ends

3:

4:
5:

6:
7:
8:

9:
10:

end if

11:
end if
12:
13: end for

latency constraints,
the ﬂow is re-transmitted in the GB-
NOMA manner at the next subframe. Then, we will introduce
the details of the two ways.

1) Successful Transmission During GF Stage: When the
ﬂow of device m is transmitted successfully during the GF
stage, the latency of 5G side transmission for device m to
transmit the ﬂow in the GF stage is given by
(cid:3)

(cid:4)

D 5G

m =

T wait

m + T trans

m

tslot,

(3)

m

where T wait
is the time slot from the generation time to
the transmission time of the ﬂow of device m, and T trans
is the GF-based transmission repetition number that the ﬂow of
the m-th device is decoded successfully, which is determined
by when the GF access repetition number satisﬁes ﬂow
decoding of the ﬂow of m-th device. The waiting time slot for
the ﬂow of m-th device is determined by

m

T wait

m =

(cid:2)

1,

(cid:2)

t g
m
frame

T

(cid:3)

t g
m mod Tframe

(cid:4)

(cid:3)Tframe − t g

m , otherwise,

< TCTU,

(4)

where TCTU is the maximum CTU transmission slot number
in a subframe.

2) Successful Transmission During GB Stage: When the
ﬂow of device m is transmitted successfully in the GB stage,
the latency of 5G side transmission for device m to transmit
the ﬂow in the GB stage is given by
(cid:3)

(cid:4)

D 5G

m =

T wait

m + T RTT

m + T retrans

m

tslot,

(5)

m

where T RTT
is the round trip time (RTT) slot number of
ACK/NACK feedback, which is set as 4 in Fig. 3. T retrans
is the GB transmission repetition number that satisﬁes ﬂow
decoding of the ﬂow of m-th device. The RTT time slot number
for the ﬂow of m-th device is given by

m

T RTT

m = Tframe − (t g

m mod Tframe).

(6)

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2345

C. Successive Interference Cancellation Decoding

The BS utilizes the successive interference cancellation
(SIC) technique to decode the ﬂows transmitted by the devices.
In accordance with the principles of NOMA, during each
iterative stage of SIC, the BS initially decodes the ﬂow char-
acterized by the strongest received power and subsequently
subtracts the successfully decoded signal from the composite
received signal. The large-scale path loss is modeled as the
free space path-loss (FSPL) model [31], which is given by

Lm =

λ2
16π2d 2m

,

(7)

where dm is the distance between the m-th device and the BS.
λ denotes the carrier wavelength. Without loss of generality,
we consider the small-scale fading of device m at RB n as
hm,n ∼ CN (0, 1).

The BS received power from m-th device at

the k-th

reception of CG i at RB n is given by

Pm,n,i (k ) = P |hm,n (k )|2L

−η
m ,

(8)

where P denotes the transmitting power of each device and η
is the path-loss attenuation factor.

We denote N sc

m,n,i (k ) as the set of devices that choose the
singleton CTUs of CG i on the n-th RB and decoded in the
SIC iteration behind ﬂow m. The ﬂow number of N sc
m,n,i (k )
m,n,i (k ). Meanwhile, we denote N cc
is given by N sc
n,i (k ) as
the set of devices that choose the collision CTUs of CG i
on the n-th RB. We assume that the received power of each
ﬂow at k-th reception of CG i at RB n follows P1,n,i (k ) ≥
P2,n,i (k ) ≥ · · · ≥ PN sc
m,n,i (k ),n,i (k ). For each iteration of SIC
decoding, the singleton CTU with the strongest received power
is decoded by treating the received but not decoded powers
of other CTUs over the same RB as the interference. Thus,
the received signal-to-interference plus noise ratio (SINR) of
the ﬂow of device m, which is allocated to CG i at RB n, is
given by

γSINR
m,n,i (k )

=

B RBN0 +

(cid:2)

Pm,n,i (k )

m (cid:2)∈N sc

m,n,i (k )

Pm (cid:2) (k ) +

(cid:2)

m (cid:2)(cid:2)∈N cc

n,i (k )

Pm (cid:2)(cid:2) (k )

, (9)

where B RB and N0 represent the bandwidth of an RB and
the unilateral power spectral density of the white noise,
respectively.

At each iterative stage, SIC decoding is successful when
the SINR γSINR
m,n,i (k ) at the repetition is larger than or equal
to the SINR threshold γth; otherwise, SIC decoding fails.
The detailed procedures of SIC decoding are outlined in
Algorithm 2.

D. TSN Side Latency Model

Algorithm 2 SIC Decoding Procedure
1: Input: γth.
2: Set m = 1
3: while m ≤ N sc
4:

m,n,i (k ), do

Based on (9), calculate the SINR γSINR
of CG i on the n-th RB at k-th repetition.
if γSINR

m,n,i (k ) ≥ γth then
Flow of device m is decoded successfully, set m =
m + 1

m,n,i (k ) of ﬂow m

else

Flow m cannot be successfully decoded
break

5:
6:

7:
8:
9:

end if

10:
11: end while

mini-slots for effective TSN integration [18]. We consider the
TSN topology as a directed graph G = {V, E}, where V is the
set of TSN switches and E represents the set of connections
between any two switches. The transmission path of each
ﬂow fm is described as a set of sequential links as E(fm ) =
(e1, . . . , ehopm ), where hopm is the hop length of ﬂow fm .
Each ﬂow is injected between different switches periodically
with the CQF protocol. For example, a ﬂow generated in
the ﬁrst slot can be forwarded to the switch in the second
slot. This transmission characteristic limits the offset time
into a reasonable range, which guarantees the deterministic
transmission latency. The TSN side latency of fm from the
BS to the receiver can be expressed based on the deduced
forwarding time as follows:

(cid:5)

D TSN

m =

tslot,

e∈E(fm )

∀fm ∈ F, e ∈ E(fm ),

(10)

where E(fm ) is the set of paths between switches that fm
passes through, and e is each element of E(fm ).

In each time slot, the length of each queue should not
exceed the maximum forwarding capacity of switch Qsize.
Thus, we deﬁne the indicator om,e (t) to represent whether
ﬂow fm occupies the queue forwarding resource at the e-th
switch during time slot t. Then the queue forwarding resource
constraint is written as
M(cid:5)

om,e (t) ≤ Qsize,

m=1
∀fm ∈ F, ∀e ∈ E(fm ), ∀t.

(11)

IV. AOS-ENHANCED FLOW SCHEDULING AND
PROBLEM FORMULATION

On the TSN side, to reduce the sojourn time, the ﬂows will
be immediately injected into the TSN network and delivered to
its receiver once successfully received by the BS. In the multi-
hop TSN network, latency is deterministic and foreseeable,
relying only on the pre-conﬁgured time slot length and routing
path. Meanwhile, we conﬁgure the TSN slot size to match
5G for proper slot alignment, as 5G URLLC features shorter

A. AoS-Enhanced Flow Scheduling

Due to the uncertainty of the arrival time of each event-
triggered ﬂow on the 5G side and the time-varying nature
of the wireless channel, the ﬂows cannot arrive at the BS
within a deterministic 5G side latency. In the BS gateway
connected with the TSN network, we implement PSFP [32]
in the system to deploy ﬁltering and control schemes for

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2346

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

Algorithm 3 AoS-Enhanced Flow Scheduling

1: Initialize the ﬂow injection policing
2: for t do
3:
4:

Cognize the information of the arrival ﬂows at t
Calculate T pre
m of each arrival ﬂow fm
for m do

m then

if Flow fm arrives the BS at t, and gm (t)tslot +
T pre

m ≤ T D
Inject ﬂow fm into the TSN network, and set πm =
1
else

The ﬂow fm is discarded, and set πm = 0

5:
6:

7:

8:

9:
10:
11:
12: end for

end if
end for

ﬂow under the deadline constraint can be affected by the
5G side sampling decision. In the following, we describe the
problem formulation of the 5G side sampling decision.

B. Problem Formulation

We aim to maximize the successfully transmitted ﬂows.
We use δm to indicate whether the ﬂow of device m is
successfully transmitted within the deadline constraint. The
ﬂow is generated at the device m during subframe τ in the
5G-TSN network. δm is given by

(cid:2)

δm (τ ) =

1, if Dm ≤ T D
m ,
0, otherwise.

(14)

Then the sum number of the successfully transmitted ﬂows

during the τ -th subframe is obtained as

N

τ
suc =

M(cid:5)

m=1

δm (τ ).

(15)

To jointly design the 5G network and TSN, we formulate
an optimization problem whose objective is to maximize the
number of long-term successfully transmitted time-sensitive
ﬂows, which is given by

∞(cid:5)

τ =1

E(N

τ
suc)

(16)

max
Aτ
NCG(cid:5)

s.t.

N CTU
i

(τ ) = NCTU, ∀τ,

(16a)

i=1
M(cid:5)

om,e (t) ≤ Qsize, ∀e, ∀t,

(16b)

m=1
the

of CGs, Aτ

where NCG is
=
number
{CG1(τ ), . . . , CGNCG (τ )} is the sampling indicator set of
each CG, CGi (τ ) = {N CTU
(τ )}
i
at each subframe τ , N CTU
(τ ) is the conﬁgured MCG CTU
i (τ ) is the
number of i-th CG in the τ -th subframe, N s
conﬁgured starting offset of the i-th CG in the τ -th subframe,
i (τ ) is the conﬁgured repetition slot number of the i-th CG
N r
in the τ -th subframe, and N GB
is the conﬁgured reserved CTU

i (τ ), N GB

i (τ ), N r

(τ ), N s

i

i

i

Fig. 4.
enhanced ﬂow scheduling.

Forwarding process in gateway combining the PSFP and the AoS-

each data ﬂow to ensure that the input ﬂow follows a new
proposed ﬂow scheduling. In the TSN network, each ﬂow fm
once successfully pre-conﬁgured, the theoretical transmission
latency on the TSN side can be calculated as

T Pre

m =

tslot.

(12)

(cid:5)

e∈E(fm )

As shown in Fig. 4, we propose the AoS-enhanced ﬂow
scheduling in PSFP, which is deployed in the BS to manage the
ﬂow injection to the TSN. Since the CQF is implemented in
the TSN, the stream ﬁlters in PSFP allow ﬂows to be injected
into a single stream gate in a ping-pong manner (injected into
Q6 and Q7 in turn). The stream ﬁlter classiﬁes each ﬂow
into a stream to a dedicated stream gate, and the stream gate
state (i.e., open or closed) depends on the AoS of each ﬂow.
The stream ﬁlter also maps each ﬂow to the ﬂow meters,
which are in charge of marking the ﬂows, on the basis of
deﬁned stream speciﬁcations, and discarding them if the ﬂow
does not comply with these speciﬁcations. To render more
ﬂows transmitted under the deadline constraint in the TSN
network, we propose the AoS-enhanced ﬂow scheduling to
record the real-time AoS metrics of each ﬂow m and apply
AoS into the ﬂow meters to indicate which ﬂow to inject into
the TSN network. When a ﬂow arrives at the gateway, the AoS
gm (t)tslot can be denoted as the 5G side latency of ﬂow m,
then the theoretically TSN side latency T pre
m , can be calculated
by the hop number between the BS and receiver. Thus, the 5G-
TSN theoretical latency can be calculated as gm (t)tslot+T pre
m .
If gm (t)tslot + T pre
m is within the deadline of ﬂow m, then
the ﬂow m complies with the speciﬁcations of the proposed
AoS-enhanced ﬂow scheduling and injected into the allocated
TSN queue; otherwise, the ﬂow m is discarded. We use πm
to indicate whether ﬂow m is injected into the TSN network,
which is deﬁned as
(cid:2)

πm =

1, gm (t)tslot + T pre
0, otherwise.

m ,
m ≤ T D

(13)

The detail of the AoS-enhanced ﬂow scheduling is shown in
Algorithm 3. It is worth noting that a successfully transmitted

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2347

repetition slot number of the i-th CG in the τ -th subframe.
Equation (16a) indicates that all the CGs are constrained by
the spectrum resource, i.e., NCTU is the total number of the
conﬁgured MCG CTUs in each τ -th subframe. Equation (16b)
is the ﬂow forwarding resource constraint, which indicates
that the size of the total ﬂows forwarded within each time slot
t should be no more than the maximum capacity per time slot
of each switch.

Equation (9) indicates that the counts of idle, singleton, and
collision CTUs determine the SINR for each device m, thereby
affecting the number of successfully transmitted ﬂows per
subframe τ . In consequence, the total successfully transmitted
ﬂow number in (16) depends on the sampling indicator of
each kind of CG. Moreover, (16a) and (16b) show that, to
transmit time-sensitive ﬂow over the 5G-TSN network within
the deadline constraint successfully, the ﬂow must satisfy a
series of requirements.

Since the BS does not fully know all the information of
the communication scenario, scheduling policies Aτ must
be optimized based on partial observation. As a result, a
ﬂow’s state transition is uncertain due to other ﬂows and the
varying environment, which is hard to solve within polynomial
time using traditional optimization methods [33], [34], [35].
Moreover, conventional gradient-based optimization tech-
niques are impractical because the search space expands as
the number of parameters increases. One promising solution
is the RL-based algorithm that can adapt
to the dynamic
environment. However, since each CG in the BS has partial
observation from the environment, the CMA algorithm should
be used to address complex cooperative control problems in
the non-stationary environment [36]. Compared to traditional
i.e., CMA-DDQN, CMA-PPO
RL-based CMA algorithms,
can reduce the complexity of hyperparameter tuning while
ensuring training stability [37].

V. PROPOSED COOPERATIVE MULTI-AGENT PROXIMAL
POLICY OPTIMIZATION APPROACH

In this section, we introduce a CMA-PPO based approach
to tackle the problem (16) by optimizing Aτ , which decom-
poses the selections in high-dimensional action space into
multiple parallel sub-tasks. Each CG in the BS can only
partially transmit ﬂows and observe ﬂow information at each
subframe τ ,
leading to suboptimal rewards. To solve this
problem, we propose a CMA approach where each CG
acts as an agent at the BS. These agents select appropriate
actions a ∈ Aτ based on the partial observation s ∈
S. The goal
is to manage the deployment of each CG
effectively, thereby maximizing the successfully transmitted
time-sensitive data ﬂows. At the beginning of each subframe
τ , each agent of the CGs ﬁrst observes the different CG’s
state which contains a set of previous state observations
Oold
the state information from
i.e.,
τ
the ﬁrst subframe to the τ − 1-th subframe. Based on the
observation sτ , each agent chooses aτ ∈ Aτ and the envi-
ronment transits to a state sτ +1 and obtains reward rτ +1
the PPO agent updates the policy
as the feedback. Then,

= {s1, . . . , sτ −1},

function according to the reward to achieve the optimization
goal. Next, the proposed CMA-PPO-based algorithm’s action,
state, and reward design are speciﬁed. Finally, we detail the
proposed CMA-PPO approach and analyze its complexity and
adaptability.

A. States Design

, N fail

τ , N ic

τ , N sc

τ , N suc
τ

The state is a representation of the current environmental
situation. The state of each subframe τ is given by sτ =
τ }. The ﬁve parameters are given
{N cc
by: the number of the collision CTUs, N cc
τ , the number of the
singleton CTUs, N sc
τ , the
number of ﬂows that have been successfully decoded at the BS
and transmitted to the receiver under the deadline constraint,
N suc
, and the number of ﬂows that have not been successfully
τ
decoded at the BS or not transmitted to the receiver under the
deadline constraint, N fail

τ , the number of the idle CTUs, N ic

.

τ

B. Actions Design

i

τ

CGs of

(τ ), N s

i (τ ), N r

(τ )}, where N CTU

the MCG-GF-NOMA framework are conﬁg-
ured at each subframe τ to access massive devices with
random ﬂows. To improve the long-term number of suc-
cessfully transmitted time-sensitive ﬂows, the BS cognizes
at each subframe τ . At each
the CTU observation Oold
step τ , the action of each i-th CG is expressed as ai
τ =
(τ ) is the
i (τ ), N GB
{N CTU
i
i
number of CTUs chosen as the i-th CG at subframe τ ,
i (τ ) is the starting time slot in a subframe of i-th CG
N s
i (τ ) is the set number of the transmission
at subframe τ , N r
repetitions of the i-th CG at subframe τ , N GB
(τ ) is the
GB repetitions number of the i-th CG at subframe τ . The
training conﬁgured parameters can be revised by considering
the constraint in (16a). As shown in (16a), the CTU number
of each i-th CG is constrained by the spectrum resources, i.e.,
(cid:6)NCG
(τ ) = NCTU. In addition, each ﬂow is con-
i=1 N CTU
i
strained by T D
m . Since extra GB retransmission only happens
(τ ) number will
when a ﬂow exceeds T D
inﬂuence GB retransmission efﬁciency. However, considering
multiple CGs results in the increment of observation space,
exponentially increasing state space size, i.e., the number of
available actions corresponds to the possible combinations
(cid:7)NCG
of conﬁgurations |Aτ | =
i (τ )| ×
|N r
i

m , the additional N GB

i=1 (|N CTU

i (τ )| × |N GB

(τ )| × |N s

(τ )|).

i

i

i

C. Rewards Design

To maximize the number of successfully transmitted ﬂows

under the constraints, we denote the reward rτ +1 as

rτ +1 = N suc

τ

,

(17)

τ

where N suc
is the total number of ﬂows that have been
successfully decoded and transmitted to the receiver under the
deadline constraint at subframe τ .

D. CMA-PPO Approach

The numerous actions and states will

inevitably result
in considerable computational latency, greatly affecting the

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2348

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

performance of RL algorithms. To address this issue, a central-
ized value function and a distributed policy function combined
framework is proposed, which can achieve distributed execu-
tion while obtaining the maximum reward.

The Actor network selects actions based on a policy ˜π;
meanwhile, another Critic network parameter θ evaluates
the rewards of the chosen actions. The global rewards are
summed as

rτ (θ) =

NCG(cid:5)

τframe(cid:5)

r (ωi )˜πθ

(cid:3)

(cid:4)

,

i
τ | s

i
τ

a

(18)

i=1

τ =1

τ | s i

(cid:6)τframe

τ =1 ˜πθ(ai

where ωi represents the sequence of experiences for the i-th
CG agent engaging with the environment, which is retained
τ ) represents
within the experience buffer.
the probability of a sequence ωi occurring. Within the con-
tinuous engagement between the agent and the environment,
the most recent reward holds greater signiﬁcance compared
to past rewards. Consequently, a discounted reward r (ω) =
(cid:6)τframe
ξτ r is employed, where ξ denotes the discount factor.
τ =1
To optimize the agent’s cumulative reward, the policy network
parameter θ is iteratively adjusted via gradient descent, which
can be formulated as

∇ˆrθ = Eω∼˜πθ(ω)

∇ log ˜πθ

Aθ(sτ , aτ )

,

(19)

(cid:8)

(cid:3)

(cid:4)

i
τ | s

i
τ

a

(cid:9)

where Aθ refers to the advantage function, which is utilized
as a substitute for the reward. The advantage function could
guarantee aτ as the best action in state sτ when selecting by
˜πθ(aτ | sτ ). We consider Vφ(sτ ) to be the value function with
state sτ , then, the advantage function is given by

Aθ(sτ , aτ ) = ˜πθ(aτ |sτ ) − Vφ(sτ ).

(20)

Due to PPO’s on-policy approach, each agent we train
is similar to the agent cognizing the data samples. The
sampling method is crucial because it ensures that the adopted
sampling data can be reproduced consistently. We consider the
probability ratio between old policies ˜πθold and new policies
˜πθ is shown as

uτ (θ) =

.

(21)

(cid:10)

(cid:11)

˜πθ(aτ | sτ )
˜πθold (aτ | sτ )

Based on (21), (18) and (19) are rewritten as
(cid:12)

(cid:13)
(cid:13)

τ | s i
ai
τ
τ | s i
ai
τ

∇˜πθ
˜πθold

(cid:14)
(cid:14) Aθold(sτ , aτ )

(cid:15)

,

(22)

∇ˆrθ = Eω∼˜πθ

(ω)

old

and

(cid:10)

(cid:11)

.

old

(ω)

Aθold(sτ , aτ )

Jθold(θ) = Eω∼˜πθ

∇˜πθ(aτ | sτ )
˜πθold (aτ | sτ )
The high variance between ˜πθ and ˜πθold can substantially
the training process.
reduce sample efﬁciency and disrupt
Thus,
the Kullback-Leibler (KL) divergence employed to
measure the variability between two probability distributions
is written as
(cid:13)

(23)

+∞

(cid:16)

(cid:14)

DKL

˜πθ(cid:8)˜πθold

=

−∞

˜πθ(aτ |sτ ) log

˜πθ(aτ |sτ )
˜πθold(aτ |sτ )

dsτ .(24)

Meanwhile, to constrain the update of θ within an accept-
able range, the objective function of PPO can be clipped by
clipping the parameter (cid:11), which is given by
(cid:13)

(cid:17)

L(θ) = ˆE

min

uτ (θ)Aθold(sτ , aτ ),
clip(uτ (θ), 1 − (cid:11), 1 + (cid:11))Aθold (sτ , aτ )

(cid:14)(cid:18)

,

(25)

where the clip function is designed to prevent huge pol-
icy updates,
thereby alleviating the issue of catastrophic
performance loss. This clip fuction aims to eliminate incen-
tives for the new policy to deviate substantially from the
if Aθold(sτ , aτ ) > 0, uτ (θ) is
old policy. Consequently,
constrained to 1 + (cid:11). Otherwise, uτ (θ) is clipped as 1 − (cid:11).

In the decentralized reward of CMA-PPO, each agent may
compete CTU resources with the others, adopting selﬁsh
behaviors to obtain the highest reward, which can detrimen-
tally affect the overall performance. To transform such selﬁsh
behaviors into cooperative ones, assigning global rewards
to the value networks of all agents can be effective. The
optimization objective of the value network with parameter φ
is calculated as

i
φ(φ) = min E

V

(cid:5)

Bi

(cid:3)

(cid:4)

i
φ(sτ ) − ˆrτ

V

2

,

(26)

where Bi represent the global experience buffer storing expe-
rience of each CG i.

Additionally,

the optimization objectives for the policy

network are deﬁned by

Jθold (θ) = Eωi ∼˜ωθ

(ωi )

old

(cid:12)

(cid:13)

˜πθ
˜πθold

(cid:14)

τ | oi
ai
τ
(cid:13)
τ | oi
ai
τ

(cid:3)

i
τ , a

i
τ

o

(cid:15)

(cid:4)

,

(cid:14) Aθold

(27)

where oi
ment of the i-th CG. ωi represents the sequence of oi
the parameters θ of each agent is updated based on ωi .

τ is the local observation to interact with the environ-
τ , and

The details of the proposed CMA-PPO algorithm are shown

in Algorithm 4.

E. Complexity and Adaptability Analysis

Compared with the online training approach,

the PPO
pre-training can be done ofﬂine in the BS, where most
computational tasks, such as policy estimation, are executed
with powerful computing ability. Thus, the complexity of the
PPO selection action is determined by the number of layers,
the sizes of input and output, and the size of the action space
|Aτ | =
(τ )|).
We deﬁne Nhid as the number of hidden layer dimensions in
CMA-PPO, and the complexity of action selecting in CMA-
PPO is calculated as O(|Aτ | × Nhid), which is of linear
level. Meanwhile, the CMA-PPO performs fast and stable
convergence in dynamic and unpredictable environments.

i=1 (|N CTU

i (τ )|×|N GB

i (τ )|×|N r

(τ )|×|N s

(cid:7)NCG

i

i

VI. SIMULATION EVALUATIONS

In this section, we show the effectiveness of the proposed
joint ﬂow scheduling scheme under different settings over 5G-
TSN networks.

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2349

Algorithm 4 CMA-PPO Aided Uplink MCG Conﬁguration
1: Input: Episode time Tepisode, action space A, policy
parameters θ, value function parameters φ, and the hyper-
parameter (cid:11).

2: Initialize the policy parameters θ, value function parame-
ters φ, hyperparameter (cid:11), and the experience buffer B

TABLE III
SIMULATION PARAMETERS

3: for episode = 1 to Tepisode do
4:
5:

Cognize the initial state S, and set reward r as 0
Initialize the actions of each CG i
for each step τ do

6:
7:

8:

9:
10:

11:

12:

13:

14:

Each agent i selects the action ai
state observation oi
τ
Execute each action ai
tion oi
τ +1, record (oi
and store ωi in Bi
for CG i do

τ , oi

τ based on its local

τ , get new local state observa-
τ , ai
τ +1) in sequence of ωi ,

θ based on the

Cognize the set of actions in the environment and
calculate the reward ˆrτ (θ)
Estimate advantage function Ai
current value function V i
φ
Calculate policy update θi based on the clip
function
, ai
Store (s i
Fit value function by taking V i
descent algorithm.

φ(φ) via gradient

τ ) in replay buffer

τ , ˆr i

τ , s i

τ +1

end for

15:
16:
17: end for

end for

A. Simulation Setups

For our simulation, we consider a 5G-TSN uplink network
with a circular area having a radius dm = 1 km, a BS located
at the center, and M devices randomly located within the
cell. All performance results are evaluated by averaging over
1000 subframes. The detailed list of additional parameters used
can be found in Table III. We display our simulation results
of MCG conﬁguration in the proposed GB-enhanced MCG-
GF-NOMA framework compared with the MCG-GF-NOMA
framework on the 5G side network. Moreover, we compare
the proposed AoS-enhanced CQF scheduling with the CQF
scheduling.

1) 5G-TSN Network Setups: In the 5G side, the mini-slots
of Nsys = 7 OFDM symbols are utilized for transmissions
with 60 kHz (μ = 2) sub-carrier space, which follows the
main guidelines for 5G NR performance evaluations presented
in [38]. We set the RB number as 4, and the CTU number
as 64. During GF and GB stages, devices access the BS with
random access and GB manner, respectively. The transmitting
power of each device is set as 23 dBm. And in each stage,
the BS decodes with SIC decoding. For the successful SIC
decoding, the SINR threshold is set as −3 dB.

In the TSN side, a TSN network with directed graph topol-
ogy is established, which contains 7 switches. Meanwhile, a
TSN gateway is set in the BS. The forwarding queue length
of each switch is set as 3, and we assume there is no cache
in each switch.

2) Flow Setups: In the IIoT scenarios, massive ﬂows are
generated according to aperiodic inter-arrival processes over
the TTIs, which have Markov properties. To simulate the
the Beta and the Poisson
bursty ﬂow process, we adopt
distribution arrival processes to model the ﬂow arrival intensity
according to the ﬂow model deﬁned in 3GPP [21], [39].

When the ﬂows follow a Beta distribution, the active devices
could only transmit with the CG with the closest starting offset,
then the ﬂows could be divided into different CGs to transmit,
and the period of each CG i is deﬁned as the period from τi−1
to τi . The ﬂows generated during (τi−1, τi ) are conﬁgured to
transmit in CG i. The ﬂow instantaneous rate in subframe τ
is given by

ρ(τ ) =

β−1

τ α−1(Tsub − τ )
T

α+β−1
sub

Beta(α, β)

,

(28)

(cid:19)

where Tsub is the total subframe number of the bursty ﬂows
τ α−1(1−τ )β−1dτ is the Beta functions
and Beta(α, β) =
with the constant parameters α and β. Then, the ﬂow’s arrival
rate in the i-th CG period is given by

1
0

Bi =

(cid:16) τi

τi−1

ρ(τ )dτ,

(29)

where (τi−1, τi ) represents the duration during which the
ﬂows conﬁgured in CG i are generated.

When the ﬂow follows the Poisson distribution [40], we
consider the actual number of active devices in subframe τ

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2350

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

Fig. 5. Arrival ﬂows with different distributions.

as Nτ . The probability density function that j devices are active
in subframe τ is given by

Pr(Nτ = j ) =

w j
j !

−w ,

e

(30)

(cid:6)∞

where w is the mean value of each subframe τ , which can
j =0 j Pr(Nτ = j ), i.e., when 10000
be calculated as w =
devices attempt to access the BS in 1000 subframes with the
Poisson distribution, the w is set as 10 at each subframe τ .
The e is the natural constant.

The arrival ﬂow distributions are shown in Fig. 5. We set the
Beta distribution parameters as α = 3 and β = 4. Meanwhile,
we conﬁgure the device numbers for both the light and heavy
access scenarios to 10000 and 50000 devices. To better eval-
uate the performance in the IIoT scenarios, we simulate three
types of time-sensitive aperiodic ﬂows, as in [41], including
close-loop control, emergency stop, and level alarm. The three
types of aperiodic ﬂows have different latency requirements
speciﬁed in Table III. Speciﬁcally, close-loop control is the
main aperiodic ﬂow transmitted for network control, while
emergency stop have a higher latency requirement than level
alarm.

B. Simulation Results

In this part, we ﬁrst evaluate the priority of the proposed
GB-enhanced MCG-GF-NOMA framework in the 5G side and
then verify the number of successfully transmitted ﬂows in
the 5G-TSN network. To better evaluate the proposed AoS-
enhanced CQF scheduling with different numbers of injected
ﬂows in TSN, we assess the TSN side transmission with
varying numbers of time-sensitive ﬂows. Finally, we simulate
the coverage performance of the proposed MCG-GF-NOMA
framework aided by the CMA-PPO in light and heavy access
scenarios.

In Fig. 6, we show how the number of successfully trans-
mitted ﬂows in the 5G side changes as the subframe index
varies with Beta distribution in light and heavy access sce-
narios. From Fig. 6(a), we observe that
the GB-enhanced
MCG-GF-NOMA framework can improve the number of
successfully transmitted ﬂows by 13.71% and 18.29% at the
ﬂow peak, compared to the MCG-GF-NOMA and SCG-GF-
NOMA frameworks in the light access scenario, respectively.

Fig. 6. Number of successfully transmitted ﬂows with Beta distribution in
5G side.

Fig. 7. Number of successfully transmitted ﬂows with Poisson distribution
in 5G side.

Meanwhile, Fig. 6(b) shows that the GB-enhanced MCG-GF-
NOMA framework can improve the number of successfully
transmitted ﬂows by more than about one and six times at the
ﬂow peak, compared to the MCG-GF-NOMA and SCG-GF-
NOMA frameworks in the heavy access scenario, respectively.
This is because the proposed MCG-GF-NOMA framework can
retransmit the ﬂows that failed to be transmitted in the previous
subframe without exceeding the deadline, and the GB manner
during retransmission can avoid collision, thus improving the
number of successfully transmitted ﬂows, especially when the
number of ﬂows increases.

In Fig. 7, we show how the number of successfully trans-
mitted ﬂows in the 5G side changes as the subframe index
varies with the Poisson distribution in light and heavy access
scenarios. From Fig. 7(a), we can see that
the proposed
MCG-GF-NOMA framework can improve the overall number
of successfully transmitted ﬂows up to 8.68% and 12.97%
compared to the MCG-GF-NOMA and SCG-GF-NOMA
frameworks for all the subframes in the light access scenario,
respectively. On the other hand, Fig. 7(b) shows that
the
proposed MCG-GF-NOMA framework can improve the over-
all number of successfully transmitted ﬂows signiﬁcantly up
to 40.13% and 88.06% compared with the MCG-GF-NOMA
and SCG-GF-NOMA frameworks for all the subframes in the
heavy access scenario, respectively.

In Fig. 8, we show how the number of successfully trans-
mitted ﬂows varies over the 5G-TSN network with Beta
and Poisson distributions in light and heavy access sce-
narios. From Fig. 8, we can see that compared with the
GB-enhanced MCG-GF-NOMA and MCG-GF-NOMA frame-
works, the SCG-GF-NOMA framework has a low efﬁciency
in transmitting time-sensitive ﬂows over the 5G-TSN network

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2351

Fig. 8. Number of successfully transmitted ﬂows over 5G-TSN network.

Fig. 9. Number of successfully transmitted ﬂows with different numbers of
injected ﬂows.

in both light and heavy access scenarios. This is because
transmitting ﬂows with the SCG-GF-NOMA framework can
lead to larger latency, i.e., the ﬂows have to start transmitting
in another subframe instead of transmitting in another CG of
the same subframe with a different start offset. Meanwhile, we
can see that the GB-enhanced MCG-GF-NOMA framework
increases the number of successfully transmitted ﬂows up
to 24.02% compared with the MCG-GF-NOMA framework,
especially with the Poisson distribution scenario. This is due
to the fact that the proposed MCG-GF-NOMA framework can
retransmit the ﬂows with collision, which are more common
in the Poisson distribution scenario. However, the proposed
AoS-enhanced CQF scheduling exhibits substantial advantages
compared to the CQF scheduling. The reason is that
the
limitations of the current 5G side spectrum transmission
ability, the number of ﬂows injected into the TSN has not
reached the switch’s forwarding capacity to prove the strength
of the AoS-enhanced CQF scheduling. This result only proves
the superiority of the proposed MCG-GF-NOMA framework.
Hence, we will vary the number of the TSN-side injected
ﬂows to show the advantage of the AoS-enhanced CQF
scheduling.

In Fig. 9, we demonstrate how the number of successfully
transmitted ﬂows changes as the number of injected ﬂows
varies. Fig. 9(a) demonstrates the number of successfully
transmitted ﬂows in closed-loop control and level alarm
scenario. From Fig. 9(a), we can see that the AoS-enhanced
CQF and CQF schedulings transmit nearly the same ﬂow
numbers in both scenarios. At the same time, in emergency

Fig. 10. Average latency and effective utilization rate under different ﬂow
scenarios.

stop and closed-loop control scenario, Fig. 9(b) shows that
the AoS-enhanced CQF scheduling can signiﬁcantly improve
the number of successfully transmitted ﬂows with Beta dis-
tribution and Poisson distribution by 82.22% and 70.29%,
respectively, compared with the CQF scheduling as injected
ﬂow number increases. This is due to that the AoS-enhanced
CQF scheduling can discard ﬂows exceeding the deadline
constraints, guaranteeing that the ﬂows injected into the TSN
network can be transmitted to the receiver within the deadline
constraints.

illustrates that

In Fig. 10, we demonstrate how the average latency and
effective utilization rate vary with different numbers of
injected ﬂows. Fig. 10(a) compares the average latency in
closed-loop control and level alarm scenario as the number
of injected ﬂows varies. The average latencies of the AoS-
enhanced CQF and CQF schedulings are nearly identical
in both Beta and Poisson distributions. However, Fig. 10(b)
shows that, compared with the CQF scheduling, the AoS-
enhanced CQF scheduling can decrease the transmission
the effective utilization
latency. Fig. 10(c)
rates of the AoS-enhanced CQF and CQF schedulings for
forwarding resources, at the TSN side, with various numbers
of injected ﬂows, are almost the same in the closed-loop
control and level alarm scenario. Fig. 10(d) shows that the
AoS-enhanced CQF scheduling can improve the TSN side
effective utilization rate in emergency stop and closed-loop
control scenario services by up to 50% compared with the
CQF scheduling. This stems from the fact that the proposed
AoS-enhanced CQF scheduling can discard ﬂows that exceed
deadline constraints, thus reducing the average latency and
improving the effective utilization rate.
In Fig. 11 and Fig. 12, we

convergence
performance of the CMA-PPO algorithm aided GB-enhanced
MCG-GF-NOMA framework over the 5G-TSN network. We

show the

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2352

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

scheduling in the TSN side network. Then, we have formu-
lated an optimization problem based on the 5G-TSN system,
aiming to maximize the number of successfully transmitted
ﬂows under different IIoT scenarios and deadline constraints.
Next, we have proposed the CMA-PPO algorithm to solve
the optimization problem by controlling the MCG conﬁgu-
ration with cognitive information of ﬂows. The simulation
results have evidently shown that
the proposed joint ﬂow
scheduling scheme aided by the CMA-PPO algorithm signiﬁ-
cantly improves the number of successfully transmitted ﬂows
compared with the MCG-GF-NOMA aided by the CMA-
DDQN algorithm and the SCG-GF-NOMA. Future work could
explore the integration of this framework with emerging 6G
technologies and investigate its applicability in other time-
sensitive transmission scenarios.

REFERENCES

[1] A. Nasrallah et al., “Ultra-low latency (ULL) networks: The IEEE
TSN and IETF DetNet standards and related 5G ULL research,” IEEE
Commun. Surveys Tuts., vol. 21, no. 1, pp. 88–145, 1st Quart., 2018.
[2] K.-C. Chen, S.-C. Lin, J.-H. Hsiao, C.-H. Liu, A. F. Molisch, and
G. P. Fettweis, “Wireless networked multirobot systems in smart facto-
ries,” Proc. IEEE, vol. 109, no. 4, pp. 468–494, Apr. 2021.

[3] F. Lin, C. Chen, N. Zhang, X. Guan, and X. Shen, “Autonomous channel
switching: Towards efﬁcient spectrum sharing for industrial wireless
sensor networks,” IEEE Internet Things J., vol. 3, no. 2, pp. 231–243,
Apr. 2016.

[4] A. Mahmood et al., “Industrial IoT in 5G-and-beyond networks: Vision,
architecture, and design trends,” IEEE Trans. Ind. Informat., vol. 18,
no. 6, pp. 4122–4137, Jun. 2022.

[5] J. Farkas, L. L. Bello, and C. Gunther, “Time-sensitive networking
standards,” IEEE Commun. Stand. Mag., vol. 2, no. 2, pp. 20–21,
Jun. 2018.

[6] S. Senk, H. K. Nazari, H.-H. Liu, G. T. Nguyen, and F. H. P. Fitzek,
“Open-source testbeds for integrating time-sensitive networking with 5G
and beyond,” in Proc. IEEE Consum. Commun. Netw. Conf., Jan. 2023,
pp. 1–7.

[7] Z. Satka, M. Ashjaei, H. Fotouhi, M. Daneshtalab, M. Sjödin, and
S. Mubeen, “A comprehensive systematic review of integration of time
sensitive networking and 5G communication,” J. Syst. Archit., vol. 138,
May 2023, Art. no. 102852.

[8] “5G NR physical layer procedures for data,” 3GPP, Sophia Antipolis,

France, Rep. TS 38.214, Mar. 2020.

[9] Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, and G. K. Karagiannidis,
“Analyzing grant-free access for URLLC service,” IEEE J. Sel. Areas
Commun., vol. 39, no. 3, pp. 741–755, Aug. 2020.

[10] M. B. Shahab, R. Abbas, M. Shirvanimoghaddam, and S. J. Johnson,
“Grant-free non-orthogonal multiple access for IoT: A survey,” IEEE
Commun. Surveys Tuts., vol. 22, no. 3, pp. 1805–1838, 3rd Quart., 2020.
[11] T. K. Le, U. Salim, and F. Kaltenberger, “An overview of physical layer
design for ultra-reliable low-latency communications in 3GPP releases
15, 16, and 17,” IEEE Access, vol. 9, pp. 433–444, 2020.

[12] IEEE Standard for Local and Metropolitan Area Networks–Bridges and
Bridged Networks-Amendment 25: Enhancements for Scheduled Trafﬁc,
IEEE Standard 802.1Qbv-2015, 2016.

[13] M. Kim, J. Min, D. Hyeon, and J. Paek, “TAS scheduling for real-time
forwarding of emergency event trafﬁc in TSN,” in Proc. Int. Conf. Inf.
Commun. Technol. Converg., Oct. 2020, pp. 1111–1113.

[14] Z. Cheng, D. Yang, W. Zhang, J. Ren, H. Wang, and H. Zhang,
“DeepCQF: Making CQF scheduling more intelligent and practicable,”
in Proc. IEEE Int. Conf. Commun., May 2022, pp. 1–6.

[15] W. Tan and B. Wu, “Long-distance deterministic transmission among
TSN networks: Converging CQF and DIP,” in Proc. IEEE Int. Conf.
Netw. Protocols, Nov. 2021, pp. 1–6.

[16] Y. Cai, X. Zhang, S. Hu, and X. Wei, “Dynamic QoS mapping and
adaptive semi-persistent scheduling in 5G-TSN integrated networks,”
China Commun., vol. 20, no. 4, pp. 340–355, Apr. 2023.

[17] Y. Liu, Y. Deng, M. Elkashlan, A. Nallanathan, and G. K. Karagiannidis,
“Optimization of grant-free NOMA with multiple conﬁgured-grants for
mURLLC,” IEEE J. Sel. Areas Commun., vol. 40, no. 4, pp. 1222–1236,
Apr. 2022.

Fig. 11. Rewards of different algorithms in light access scenario.

Fig. 12. Rewards of different algorithms in heavy access scenario.

compare it with the CMA-DDQN algorithm aided MCG-GF-
NOMA framework in both light and heavy access scenarios
with Beta distribution and Poisson distribution. In the TSN
network, we deploy AoS-enhanced CQF policy to forward
ﬂows. Fig. 11 and Fig. 12 show that the CMA-PPO algorithm
aided GB-enhanced MCG-GF-NOMA framework can achieve
more successfully transmitted ﬂows over the 5G-TSN network,
Meanwhile, the manifestation is even more pronounced in
the heavy access scenario. From both Fig. 11 and Fig. 12,
we can observe that the proposed algorithm converges faster
than the CMA-DDQN aided MCG-GF-NOMA algorithm. This
is because the proposed CMA-PPO algorithm can adjust the
learning rate at each iteration to speed up the convergence.
Moreover,
the CMA-PPO algorithm can achieve a greater
reward than that of the CMA-DDQN algorithm when the
algorithm converges. This is due to the fact that the proposed
algorithm can improve the total reward by decreasing the
learning rate when the updated policy approximates the local
optimal solution.

VII. CONCLUSION

In this paper, we have proposed a novel joint ﬂow schedul-
ing scheme for the 5G-TSN uplink network to improve
the number of successfully transmitted ﬂows. In the 5G
side network, we have designed a novel MCG-GF-NOMA
framework. Meanwhile, we introduced an AoS-enhanced CQF

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

ZHAO et al.: JOINT FLOW SCHEDULING SCHEME FOR THE UPLINK OF 5G-TSN IN IIoT SYSTEMS

2353

[18] M. Li, S. Guo, C. Chen, C. Chen, X. Liao, and X. Guan, “DecAge:
Decentralized ﬂow scheduling for industrial 5G and TSN integrated
networks,” IEEE Trans. Netw. Sci. Eng., vol. 11, no. 1, pp. 543–555,
Aug. 2024.

[19] Y. Huang, S. Wang, X. Zhang, T. Huang, and Y. Liu, “Flexible cyclic
queuing and forwarding for time-sensitive software-deﬁned networks,”
IEEE Trans. Netw. Service Manag., vol. 20, no. 1, pp. 533–546,
Aug. 2023.

[20] Y. Chen et al., “CFS: A CQF-based fast scheduling scheme for
time-sensitive networking,” in Proc. Chin. Control Conf., Jul. 2023,
pp. 6221–6226.

[21] J. Navarro-Ortiz, P. Romero-Diaz, S. Sendra, P. Ameigeiras, and
J. M. Lopez-Soler, “A survey on 5G usage scenarios and trafﬁc models,”
IEEE Commun. Surveys Tuts., vol. 22, no. 2, pp. 905–929, 2nd Quart.,
2020.

[22] H. Liu, M. Li, F. Gu, Q. Li, W. Zhang, and S. Guo, “End-to-end ﬂow
scheduling optimization for industrial 5G and TSN integrated networks,”
in Proc. IEEE Global Commun. Conf., Dec. 2024, pp. 1797–1802.
[23] Y. Zhang, Q. Xu, C. Chen, M. Li, X. Guan, and T. Q. S. Quek, “Seamless
scheduling for NFV-enabled 5G-TSN network: A full-path AoI based
method,” IEEE Trans. Ind. Informat., vol. 20, no. 12, pp. 13513–13525,
Dec. 2024.

[24] R. Kumar, D. Sinwar, and V. Singh, “QoS aware resource alloca-
tion for coexistence mechanisms between eMBB and URLLC: Issues,
challenges, and future directions in 5G,” Comput. Commun., vol. 213,
pp. 208–235, Jan. 2024.

[25] N. Ye, H. Han, L. Zhao, and A.-H. Wang, “Uplink nonorthogonal
multiple access technologies toward 5G: A survey,” Wireless Commun.
Mobile Comput., no. 1, pp. 1–26, Jun. 2018.

[26] M. Gerami and B. Singh, “Conﬁgured grant for ultra-reliable and low-
latency communications: Standardization and beyond,” IEEE Commun.
Stand. Mag., vol. 6, no. 4, pp. 40–47, Dec. 2022.

[27] F. Ihle, S. Lindner, and M. Menth, “P4-PSFP: P4-based per-stream
ﬁltering and policing for time-sensitive networking,” IEEE Trans. Netw.
Service Manag., vol. 21, no. 5, pp. 5273–5290, Oct. 2024.

[28] G. Patti, L. L. Bello, and L. Leonardi, “Deadline-aware online schedul-
ing of TSN ﬂows for automotive applications,” IEEE Trans. Ind.
Informat., vol. 19, no. 4, pp. 5774–5784, Apr. 2023.

[29] J. Yan, W. Quan, X. Jiang, and Z. Sun, “Injection time planning:
Making CQF practical in time-sensitive networking,” in Proc. IEEE
Conf. Comput. Commun., 2020, pp. 616–625.

[30] H. Tang, J. Wang, Z. Tang, and J. Song, “Scheduling to Minimize
age of Synchronization in wireless broadcast networks with random
updates,” IEEE Trans. Wireless Commun., vol. 19, no. 6, pp. 4023–4037,
Jun. 2020.

[31] S. Sun et al., “Propagation path loss models for 5G urban micro- and
macro-cellular scenarios,” in Proc. IEEE Veh. Technol. Conf., May 2016,
pp. 1–6.

[32] IEEE Standard for Local and Metropolitan Area Networks–Bridges and
Bridged Networks-Amendment 28: Per-Stream Filtering and Policing,
IEEE Standard 802.1Qci-2017, 2017.

[33] H. V. Hasselt, A. Guez, and D. Silver, “Deep reinforcement learning
with double Q-learning,” in Proc. Nat. Conf. Artif. Intell., Mar. 2016,
pp. 2094–2100.

[34] R. Zhang et al., “Interactive AI with retrieval-augmented generation for
next generation networking,” IEEE Netw., vol. 38, no. 6, pp. 414–424,
Nov. 2024.

[35] Y. Xu et al., “Decentralization of generative AI via mixture of experts for
wireless networks: A comprehensive survey,” 2025, arXiv:2504.19660.
[36] K. Liu et al., “Deadline-constrained multi-agent collaborative trans-
mission for delay-sensitive applications,” IEEE Trans. Cogn. Commun.
Netw., vol. 9, no. 5, pp. 1370–1384, Oct. 2023.

[37] C. Yu et al., “The surprising effectiveness of PPO in cooperative
multi-agent games,” in Proc. 36th Int. Conf. Neural Inf. Process. Syst.,
Dec. 2022, pp. 24611–24624.

[38] S. Parkvall, E. Dahlman, A. Furuskar, and M. Frenne, “NR: The new
5G radio access technology,” IEEE Commun. Stand. Mag., vol. 1, no. 4,
pp. 24–30, Dec. 2017.

[39] S. K. Sharma and X. Wang, “Toward massive machine type communi-
cations in ultra-dense cellular IoT networks: Current issues and machine
learning-assisted solutions,” IEEE Commun. Surveys Tuts., vol. 22, no. 1,
pp. 426–471, 1st Quart., 2020.

[40] T. N. Weerasinghe, V. Casares-Giner, I. A. M. Balapuwaduge, F. Y. Li,
and M.-C. Vochin, “A pseudo-Bayesian subframe based framework for
grant-free massive random access in 5G NR networks,” in Proc. Int.
Conf. Comput. Commun. Netw., Jul. 2022, pp. 1–7.

[41] J. García-Morales, M. C. Lucas-Estañ, and J. Gozalvez, “Latency-
sensitive 5G RAN slicing for industry 4.0,” IEEE Access, vol. 7,
pp. 143139–143159, 2019.

of

IEEE)

School

Jian Zhao (Student Member,
received
the B.S. degree from the School of Computer
Science and Technology and the M.E. degree
Software Engineering
from the
from Shandong University,
Jinan, Shandong,
China. He is currently pursuing the Doctor’s
degree with the School of
Information and
Communication Engineering, Beijing University
of Posts and Telecommunications, Beijing, China.
His research interests include wireless commu-
nication,
industrial Internet of Things, and time
sensitive networking.

of

IEEE)

Information

is cur-
Tao Wang (Student Member,
rently pursuing the Doctor’s degree with the
and Communication
School
Engineering, Beijing University of Posts
and
Telecommunications, Beijing, China. His research
interests include wireless communication, extremely
large scale antenna array, and time sensitive
networking.

Haonan Tong (Member, IEEE) received the B.S.
degree from the School of Electrical and Information
Engineering, Tianjin University, Tianjin, China, and
the Ph.D. degree with the School of Information
and Communication Engineering, Beijing University
of Posts and Telecommunications, Beijing, China.
From 2023 to 2024, he was a Visiting Researcher
with the College of Computing and Data Science,
Nanyang Technological University, Singapore. His
research interests include machine learning in wire-
less communication, digital
twin, and semantic
communications.

Nuocheng Yang (Student Member, IEEE) received
the B.S. degree from the Beijing University of Posts
and Telecommunications, Beijing, China, in 2021,
where he is currently pursuing the Ph.D. degree with
the Information and Communication Engineering
Department. His research interests include rein-
forcement learning, computing power networks, and
machine learning in wireless networks.

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

2354

IEEE TRANSACTIONS ON COGNITIVE COMMUNICATIONS AND NETWORKING, VOLUME 12, 2026

Changchuan Yin (Senior Member, IEEE) received
the Ph.D. degree in signal and information pro-
cessing from the Beijing University of Posts and
Telecommunications, Beijing, China, in 1998, where
he is currently serving as a Professor with the School
of Information and Communication Engineering.
In 2004, he worked as a Visiting Scholar with
the Faculty of Science, the University of Sydney,
Sydney, NSW, Australia. From 2007 to 2008, he held
a visiting position with the Department of Electrical
and Computer Engineering, Texas A&M University,
College Station, TX, USA. His research interests include wireless networks
and statistical signal processing. He was a co-recipient of the IEEE Marconi
Prize Paper Award in 2023 and the IEEE International Conference on Wireless
Communications and Signal Processing Best Paper Award in 2009. He has
contributed as a Symposium Co-Chair and Technical Program Committee
Member for numerous IEEE conferences.

Dusit Niyato (Fellow, IEEE) received the B.Eng.
degree from the King Mongkuts
Institute of
Technology Ladkrabang, Thailand, and the Ph.D.
degree in electrical and computer engineering from
the University of Manitoba, Canada. He is a
Professor with the College of Computing and
Data Science, Nanyang Technological University,
Singapore. His research interests are in the areas
of mobile generative AI, edge intelligence, quan-
tum computing and networking, and incentive
mechanism design.

Authorized licensed use limited to: SOUTH CHINA UNIVERSITY OF TECHNOLOGY. Downloaded on March 31,2026 at 06:59:32 UTC from IEEE Xplore.  Restrictions apply.

