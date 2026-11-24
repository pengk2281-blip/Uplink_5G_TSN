using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

partial class InfeedOverlapReplay {
    string continuationPolicy;
    StreamWriter comparisons, contestedBatches;
    long lastComparisonCut = -1;

    partial void OpenContinuationAudit(string policy, string output) {
        continuationPolicy = policy;
        comparisons = new StreamWriter(Path.Combine(output, "choices.csv"));
        contestedBatches = new StreamWriter(Path.Combine(output, "contested_batches.csv"));
        comparisons.WriteLine("cut_ns,order,menu,vehicle_mask,press_mask,fit_first,vehicle_first,press_first,chosen_before_force,bsr_sample_ns,bsr_public_ns,bsr_after_booking_IP_B,press_public_ns,press_floor_IP_B,partial_vehicle_ids,actual_press_ids,all_matching_vehicle_ids,all_matching_press_ids");
        contestedBatches.WriteLine("cut_ns,first_gateway,second_gateway");
    }

    partial void CloseContinuationAudit() {
        comparisons.Dispose();
        contestedBatches.Dispose();
    }

    int OldestInGroup(int group, int anchor) {
        int first = -1;
        long oldest = long.MaxValue;
        for (int i = 0; i < Ring.Length; i++) {
            int gw = Ring[(anchor + i) % Ring.Length];
            if ((group & (1 << gw)) == 0) continue;
            long since = Math.Max(states[gw].Since, states[gw].LastIssue);
            if (since >= oldest) continue;
            oldest = since;
            first = gw;
        }
        return first;
    }

    string ActualMessages(int mask, bool vehicle, long cut) {
        // Runs after the choice. Private message IDs go only to the evaluator and receipt writer.
        List<long> result = new List<long>();
        for (int gw = 0; gw < states.Length; gw++) {
            if ((mask & (1 << gw)) == 0) continue;
            long reference = vehicle ? states[gw].BSRSample / Period * Period :
                                       Aligned(cut, pressPhase, 60000000000L);
            foreach (var msg in queues[gw,vehicle ? 0 : 1]) {
                bool matches = vehicle ? msg.Sent > 0 && msg.FirstCut == reference : msg.Born == reference;
                if (matches) {
                    result.Add(msg.Id);
                    targets.Add(msg.Id);
                }
            }
        }
        return String.Join("|", result);
    }

    partial void CompareContinuation(int menu, int anchor, long cut, int order, ref int best) {
        const int allVehicles = (31 << 9), allPress = 511;
        if ((menu & allVehicles) == 0 || (menu & allPress) == 0) return;
        foreach (var grant in grants) menu &= ~(1 << grant.Gw);
        int cars = 0, press = 0;
        for (int gw = 9; gw < 14; gw++) {
            if ((menu & (1 << gw)) != 0 && states[gw].LastBsrFromVehicleProbe && states[gw].Estimate() > 0)
                cars |= 1 << gw;
        }
        if (cars == 0) return;
        for (int gw = 0; gw < 9; gw++)
            if ((menu & (1 << gw)) != 0 && EstimateFloor(gw, cut) > 0)
                press |= 1 << gw;
        if (press == 0) return;
        int fit = best, carFirst = OldestInGroup(cars, anchor), pressFirst = OldestInGroup(press, anchor);
        if (((cars | press) & (1 << fit)) != 0) {
            if (continuationPolicy == "vehicle_first") best = carFirst;
            if (continuationPolicy == "press_first") best = pressFirst;
        }
        var car = states[carFirst]; var station = states[pressFirst];
        long pressPublic = station.Estimate() > 0 ? station.BSRPublished : station.SRPublished;
        Require(car.BSRPublished < cut && pressPublic < cut, "future report");
        string numbers = String.Join(",", new long[]{cut, order, menu, cars, press, fit, carFirst, pressFirst,
            best, car.BSRSample, car.BSRPublished, car.Estimate(), pressPublic, EstimateFloor(pressFirst,cut)});
        comparisons.WriteLine(String.Join(",", new string[]{numbers,ActualMessages(1<<carFirst,true,cut),
            ActualMessages(1<<pressFirst,false,cut),ActualMessages(cars,true,cut),ActualMessages(press,false,cut)}));
        lastComparisonCut = cut;
    }

    partial void EndContinuationBatch(long cut) {
        if (cut != lastComparisonCut) return;
        contestedBatches.WriteLine(String.Join(",", new long[]{cut, grants[0].Gw,
            grants.Count > 1 ? grants[1].Gw : -1}));
    }
}
