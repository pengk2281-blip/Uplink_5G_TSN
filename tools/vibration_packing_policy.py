"""Build the packing successor from the frozen replay without changing archived sources."""
import os
from pathlib import Path
import subprocess

from tools import compare_vibration_global as original
from tools.compare_vibration_service import change, radio


def compile_policy(box):
    box = Path(box).resolve()
    original.compile_global(box)
    path = box / "Executor.cs"
    source = path.read_text(encoding="utf-8")
    for old, new in (
        ("SetGlobalPolicy(lines[6],box);", "SetGlobalPolicy(lines[6],box); OpenPacking(config,box);"),
        ("CloseGlobal();", "CloseGlobal(); ClosePacking();"),
        ("ChooseGlobal(mask,anchor,cut,order,ref best);", "PackingChoice(mask,anchor,cut,order,ref best);"),
        ("grants.Add(g);", "grants.Add(g); AccountBooking(g,cut);"),
        ("public bool VehicleProbe;", "public bool PackingForced; public int ShortIp,MiddleIp; public bool VehicleProbe;"),
        ("for(int cls=0;cls<3;cls++) {", """for(int rank=0;rank<3;rank++) {
            int cls=packWaveFirst && rank>0 ? 3-rank : rank;
            if(remaining>0 && rank>0)
                Require(queues[g.Gw,0].Count==0 && (rank!=2 || queues[g.Gw,packWaveFirst?2:1].Count==0),
                        "higher-priority payload left unserved");"""),
        ("if(cls==2)g.PublicRecord.WaveIp+=n;", """if(cls==0)g.ShortIp+=n;
                if(cls==1)g.MiddleIp+=n;
                if(cls==2)g.PublicRecord.WaveIp+=n;"""),
        ("Serve(g,start,cut);", "Serve(g,start,cut); WritePackedGrant(g,cut);"),
    ):
        source = change(source, old, new)
    path.write_text(source, encoding="utf-8")
    path_radio = box / "Radio.cs"
    source = change(path_radio.read_text(encoding="utf-8"),
                    "waiting.RemoveAt(i);", "AccountDecodedNonWave(x,cut); waiting.RemoveAt(i);")
    path_radio.write_text(source, encoding="utf-8")
    exe = box / "PackingReplay.exe"
    compiler = Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe),
                    str(path), str(path_radio), str(radio.HERE/"VibrationService.cs"),
                    str(radio.HERE/"VibrationGlobal.cs"), str(radio.HERE/"VibrationPacking.cs")],
                   check=True, env={**os.environ, "TEMP":str(box), "TMP":str(box)})
    return exe
