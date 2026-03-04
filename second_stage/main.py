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

def run(log_file=None):
    command = [
        "python", "./launch.py", "run",
        "--base_model", "../../models/llama2-13b-hf/",
        "--cuda_device", "2",
        "--log_file", f"{log_file}"
    ]
    subprocess.run(command)

def help():
    command = [
        "python", "./launch.py", "help",
    ]
    subprocess.run(command)

if __name__ == "__main__":
    # second stage
    datasets = "arc-c;arc-e;boolq;obqa;piqa;siqa;hellaswag;winogrande"
    gen(datasets, multi_task=True, adapter_name="mola")
    run(log_file="llama2-13b-ours-hellaswag")