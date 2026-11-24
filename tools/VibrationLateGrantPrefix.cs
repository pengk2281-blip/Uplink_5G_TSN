using System;
using System.IO;
using System.Security.Cryptography;
using System.Collections.Generic;

partial class InfeedOverlapReplay {
    StreamWriter lateCheckpoint;
    readonly HashSet<long> lateCuts = new HashSet<long>();
    SHA256 lateHash;
    readonly byte[] lateBytes = new byte[65536];
    int lateSize;
    long lateGrants;
    void OpenLatePrefix(string config, string output) {
        foreach (var line in File.ReadLines(Path.Combine(config, "late_cuts")))
            lateCuts.Add(long.Parse(line));
        lateHash = SHA256.Create();
        lateCheckpoint = new StreamWriter(Path.Combine(output, "prefix.csv"));
        lateCheckpoint.WriteLine("cut_ns,order,prior_grants,prefix_sha256,mask");
    }
    void HashGrantLong(long v) {
        for (int i=0; i<8; i++) {
            lateBytes[lateSize++] = (byte)v;
            v >>= 8;
        }
        if (lateSize == lateBytes.Length) {
            lateHash.TransformBlock(lateBytes,0,lateSize,lateBytes,0);
            lateSize=0;
        }
    }
    void HashIssuedGrant(long cut, Grant g) {
        if(lateCuts.Contains(cut)) {
            lateHash.TransformFinalBlock(lateBytes,0,lateSize);
            byte[] previous=lateHash.Hash;
            string hex=BitConverter.ToString(previous).Replace("-","").ToLowerInvariant();
            lateCheckpoint.WriteLine(cut+","+g.Order+","+lateGrants+","+hex+","+g.CandidateMask);
            lateHash.Initialize();
            Array.Copy(previous,lateBytes,previous.Length);
            lateSize=previous.Length;
        }
        HashGrantLong(cut); HashGrantLong(g.Order); HashGrantLong(g.Gw); HashGrantLong(g.Pos);
        HashGrantLong(g.First); HashGrantLong(g.Width); HashGrantLong(g.ServiceCapacity);
        HashGrantLong(g.CandidateMask); HashGrantLong(g.Published); HashGrantLong(g.Sample);
        lateGrants++;
    }
}
