"""Build the continuous policy against the archived global replay, without modifying its sources."""
import os
from pathlib import Path
import subprocess

from tools import compare_vibration_global as global_replay
from tools.compare_vibration_service import change, radio


def compile_policy(box):
    box = Path(box).resolve()
    global_replay.compile_global(box)
    path = box / "Executor.cs"
    source = path.read_text(encoding="utf-8")
    for before, after in (
        ("SetGlobalPolicy(lines[6],box);", "SetGlobalPolicy(lines[6],box); OpenContinuous(config,box);"),
        ("CloseGlobal();", "CloseGlobal(); CloseContinuous();"),
        ("public bool VehicleProbe;", "public PressProbe ShortProbe; public bool VehicleProbe;"),
        ("public bool FromVehicleProbe;", "public PressProbe ShortProbe; public bool FromVehicleProbe;"),
        ("FromVehicleProbe=g.VehicleProbe}", "ShortProbe=g.ShortProbe,FromVehicleProbe=g.VehicleProbe}"),
        ("states[n.Gw].Observe(n,limits);", "states[n.Gw].Observe(n,limits); ObserveShort(n,cut);"),
        ("ChooseGlobal(mask,anchor,cut,order,ref best);",
         """decisionWindow=false; decisionReference=best;
            ChooseGlobal(mask,anchor,cut,order,ref best);
            if(!decisionWindow) ApplyShort(mask,anchor,cut,order,ref best);"""),
        ("grants.Add(g);", "grants.Add(g); RecordContinuousGrant(g,cut,start);"),
    ):
        source = change(source, before, after)
    path.write_text(source, encoding="utf-8")
    policy = (radio.HERE/"VibrationGlobal.cs").read_text(encoding="utf-8")
    hook = 'best=globalPolicy=="global_calendar"?calendar:feedback;'
    policy = change(policy, hook, hook + """
        decisionWindow=true; decisionReference=best;
        ApplyContinuousWave(mask,anchor,cut,order,release,slots,w0,w1,inherited,ref best);
        ApplyShort(mask,anchor,cut,order,ref best);""")
    (box/"Global.cs").write_text(policy, encoding="utf-8")
    exe = box/"ContinuousReplay.exe"
    compiler = Path(os.environ["SystemRoot"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/optimize+", "/platform:x64", "/out:"+str(exe),
                    str(path), str(box/"Global.cs"), str(box/"Radio.cs"),
                    str(radio.HERE/"VibrationService.cs"), str(radio.HERE/"VibrationContinuous.cs")],
                   check=True, env={**os.environ,"TEMP":str(box),"TMP":str(box)})
    return exe
