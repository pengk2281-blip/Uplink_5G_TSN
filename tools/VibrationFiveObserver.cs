using System;
using System.IO;

partial class InfeedOverlapReplay {
    StreamWriter fivePublic, fiveQueue;

    void OpenFiveObserver(string output) {
        fivePublic = new StreamWriter(Path.Combine(output, "five_public.csv"));
        fivePublic.WriteLine("cut_ns,gateway,eligible,demand_estimate,bsr_upper_ip,bsr_sample_ns,bsr_public_ns,sr_sample_ns,sr_public_ns,last_empty_sample_ns,waiting_since_ns,last_issue_start_ns,issued_count,cum_capacity_ip,press_short_recognized,calendar_booked_stat_ip,confirmed_nonwave_ip,feedback_stat_upper_ip,feedback_last_stat_ns,calendar_booked_wave_total_ip,confirmed_wave_total_ip,pending_count,pending_capacity_ip,pending_start_public_capacity,visible_mcs");
        fiveQueue = new StreamWriter(Path.Combine(output, "five_queue.csv"));
        fiveQueue.WriteLine("cut_ns,gateway,queue_class,flow,id,born_ns,due_ns,sent_ip,unsent_ip");
    }

    void CloseFiveObserver() {
        fivePublic.Dispose();
        fiveQueue.Dispose();
    }

    static bool InsideFiveWindow(long cut) {
        // Compute the nearby integral minute even when both reports precede it.
        const long minute = 60000000000L, lead = 100000000L, tail = 500000000L;
        long shifted = cut + lead;
        if (shifted % minute > lead + tail) return false;
        switch (shifted / minute) {
            case 285: case 404: case 414: case 613: case 739: return true;
            default: return false;
        }
    }

    void SnapshotFive(long cut) {
        if (!InsideFiveWindow(cut)) return;
        // Called after consuming strictly published feedback and releasing arrivals,
        // before either choice or any current-batch capacity is booked.
        long release = CurrentRelease(0, cut);
        for (int gw = 0; gw < 17; ++gw) {
            var state = states[gw];
            int estimate = state.Estimate();
            long sample = estimate < 0 ? state.SRSample : state.BSRSample;
            long largeRelease = gw < 2 ? Math.Max(release, WaveRelease(cut)) : release;
            bool recognized = gw < 9 && estimate != 0 && state.LastEmpty >= 0 &&
                state.LastEmpty >= largeRelease && sample > state.LastEmpty;
            int pendingCount = 0, pendingCapacity = 0;
            string pending = "";
            foreach (var tx in waiting) {
                if (tx.Gw != gw) continue;
                Require(tx.Public >= cut, "stale observed pending transmission");
                if (pendingCount > 0) pending += " ";
                pending += tx.Start + ":" + tx.Public + ":" + tx.Cap;
                ++pendingCount;
                pendingCapacity += tx.Cap;
            }
            Require(state.BSRPublished < cut && state.SRPublished < cut, "unpublished observed demand");
            bool currentCredit = gw < 9 && credit[gw].Release == release;
            var fields = new long[]{cut, gw, estimate != 0 ? 1 : 0, estimate, state.Upper,
                state.BSRSample, state.BSRPublished, state.SRSample, state.SRPublished,
                state.LastEmpty, state.Since, state.LastIssue, state.Issued, state.Cum,
                recognized ? 1 : 0, gw < 9 && bookingPeriod == release ? bookedStat[gw] : 0,
                gw < 9 && decodedPeriod == release ? decodedNonWave[gw] : 0,
                gw < 9 ? (currentCredit ? credit[gw].Upper : ContractSize(gw)) : -1,
                currentCredit ? credit[gw].LastPublic : -1,
                gw < 2 ? bookedWave[gw] : -1, gw < 2 ? confirmedWaveIp[gw] : -1,
                pendingCount, pendingCapacity};
            fivePublic.WriteLine(String.Join(",", fields) + "," + pending + "," + mcsTrace[rowOffset + gw]);
            long counted = 0;
            for (int cls = 0; cls < 3; ++cls) {
                foreach (var msg in queues[gw, cls]) {
                    int left = msg.F.Ip - msg.Sent;
                    Require(left > 0 && msg.Born <= cut, "unexpected observed private queue");
                    counted += left;
                    fiveQueue.WriteLine(String.Join(",", new long[]{cut, gw, cls, msg.Code, msg.Id,
                        msg.Born, msg.Born + msg.F.Ttl, msg.Sent, left}));
                }
            }
            Require(counted == queued[gw], "observed queue differs from terminal byte accounting");
        }
    }
}
