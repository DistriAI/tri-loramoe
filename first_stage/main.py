import subprocess

def gen(dataset, multi_task=False, adapter_name="lora"):
    command = [
    "python", "launch.py", "gen",
    "--template", f"{adapter_name}",
    "--tasks", f"{dataset}",
    "--multi_task", f"{multi_task}",
    "--adapter_name", f"{adapter_name}"
    ]
    subprocess.run(command)

def run(log_file="ft_models"):
    command = [
        "python", "./launch.py", "run",
        "--base_model", "../../models/llama3-8b/",
        "--cuda_device", "0",
        "--log_file", f"{log_file}"
    ]
    subprocess.run(command)

def help():
    command = [
        "python", "./launch.py", "help",
    ]
    subprocess.run(command)

if __name__ == "__main__":
    # first stage
    # datasets = "cluster_0;cluster_1;cluster_2;cluster_3"
    # datasets = "arc-c;arc-e;boolq;obqa;piqa;siqa;hellaswag;winogrande"
    # gen(datasets, multi_task=True, adapter_name="mola")
    # run(log_file="mola_instruct")

    datasets = ["arc-c", "arc-e", "boolq", "obqa", "piqa", "siqa", "hellaswag", "winogrande"]
    for dataset in datasets:
        gen(dataset, multi_task=False, adapter_name="lora")
        run(log_file=f"llama3-8b-epoch2-1e-5_{dataset}")