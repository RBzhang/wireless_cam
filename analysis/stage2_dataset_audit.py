"""Audit the existing GOP-17 dataset without loading or training any model."""
import json
from pathlib import Path

from reds_gop_dataset import RealAnalogREDSGOP,SPLITS,RATES
from analog_data_analysis import OUT


def run():
    sets={name:set(scenes) for name,scenes in SPLITS.items()}
    assert len(set.union(*sets.values()))==270
    assert not any(sets[a]&sets[b] for a,b in (("train","val"),("train","test"),("val","test")))
    report={"gop":17,"rates_ksps":list(RATES),"splits":{},
            "keyframe_condition":"ideal_digital_keyframe_GT",
            "checkpoint_path":None,"model_config_path":None,
            "model_input_adapter":"unknown until existing model code is supplied"}
    for split in SPLITS:
        ds=RealAnalogREDSGOP(split=split)
        first=ds[0]
        assert first["analog_frames"].shape==(17,1,240,320)
        assert first["ideal_digital_keyframe"].shape==(1,240,320)
        assert set(rate for _,rate,_ in ds.index)==set(RATES)
        assert set(scene for scene,_,_ in ds.index)==sets[split]
        report["splits"][split]={"scene_count":len(sets[split]),"gop_count":len(ds),
                                  "first_scene":min(sets[split]),"last_scene":max(sets[split])}
    path=OUT/"stage2"/"dataset_audit.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(path)


if __name__=="__main__":run()
