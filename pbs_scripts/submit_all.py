import os
from pathlib import Path
import yaml
from string import Template

# Get absolute paths
project_root = Path(__file__).resolve().parents[1]
config_dir = project_root / "experiments" / "configs"
output_dir = project_root / "experiments" / "outputs"
pbs_template_path = Path(__file__).parent / "templates" / "generic.pbs"
pbs_out_dir = Path(__file__).parent / "generated"
pbs_out_dir.mkdir(exist_ok=True)


# Load PBS template
template_text = pbs_template_path.read_text()
template = Template(template_text)

for config_path in config_dir.glob("*.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    job_name = cfg["benchmark_name"] + cfg.get("bbob_id", 'x')
    additional_name = cfg["additional_name"]
    queue = cfg["queue"]
    mem = cfg["mem"]
    method = cfg["method"]

    job_name = job_name + '_' + method + '_' + additional_name 

    cores = cfg.get("cores", 1)
    log_path = project_root / "experiments" / f"logs/{job_name}.log"

    # Fill template
    pbs_content = template.substitute(
        job_name=job_name,
        cores=cores,
        log_path=log_path,
        config_path=config_path.resolve(),
        mem = mem, 
        queue=queue
    )

    cfg["path"] = str(output_dir)
    with open(config_path, "w") as f:
        yaml.safe_dump(cfg, f)

    # Save PBS file
    pbs_file = pbs_out_dir / f"{job_name}.pbs"
    pbs_file.write_text(pbs_content)

    # Submit job
    os.system(f"qsub {pbs_file}")
    print(f"Submitted {job_name} ({cores} cores)")

print("All jobs submitted.")
