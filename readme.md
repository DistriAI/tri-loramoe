# **Project Introduction**
Official repo of **Tri-LoRAMoE: Tackling Multi-Task Conflict via a Task-Guided Two-Stage Training Paradigm with General Knowledge Personalization**.
***
In this paper, we propose the **Tri-LoRAMoE** algorithm. Built upon a *two-stage* fine-tuning paradigm, *task-guided* learning, and *general knowledge transfer*, the algorithm addresses the issue of **cross-domain interference** arising from the integration of LoRA and MoE in multi-task scenarios of large language models.
***
![overview](./assets/overview.png)
# **Getting Started**
## **Dependencies**
This code requires as following
- conda 24.9.2
- python 3.10.18
- torch 2.5.1
- datasets 2.17.0
- numpy 2.2.6
- pandas 2.3.1

You can configure the environment with the following command
```bash
conda env create -f environment.yml
```
## Datasets
In our experiment, we used eight common sense reasoning task datasets from hugging face. The dataset tags are: **allenai/ai2_arc[includes arc-c and arc-e]**, **google/boolq**, **allenai/openbookqa**, **ybisk/piqa**, **allenai/social_i_qa**, **Rowan/hellaswag**, **allenai/winogrande**.

You can also download the dataset we used directly from the following link. [Click here to access the folder.](https://drive.google.com/drive/folders/1_8PEUZ53f145VJ4EMd96Sw4kQ9IS6WKE?usp=sharing)
## Baselines
You can use [here](https://github.com/TUDB-Labs/MoE-PEFT/tree/main) to implement **LoRA(Single)**, **LoRA(Mixed)**, **MixLoRA**, **LoRAMoE**, and **MoLA** algorithms. We have not modified them much. You only need to change the way the dataset is loaded and the alignment parameters for a fair comparison. Here are the changes you need to make:

```
r=16, lora_alpha=32, num_experts=8, top_k=2
```
Similarly, you can implement the **TT-LoRA MoE** algorithm by simply modifying our code. What you need to do is as follows,
1. Modify `second_stage/templates/mola.json` num_experts=8, top_k=1
2. Please change `second_stage/moe_peft/model.py` **line 768** to `datasets = "arc-c;arc-e;boolq;obqa;piqa;siqa;hellaswag;winogrande"`.
3. Delete **lines 95 to 114** in the file `second_stage/moe_peft/model.py`.
## Usage
### Train and Test
Please use the following command to complete the operation of our algorithm
#### First-stage
```bash
cd first_stage
python main.py
```
You can modify the model name in **line 17** of the `first_stage/main.py` file.
After training, the model will be saved in the `first_stage/ft_models` folder.  
Please move it to the `models` folder of `second_stage`.
The model files should be organized as shown below:
```.
models
├── base_model_name                                             
│   ├── single // instruct(general expert init)                                    
│   │   ├── all  
|   │   │   ├── adapter_config.json
|   │   │   ├── adapter_model.bin  
│   │   ├── specifical dataset // arc-c, arc-e, boolq, obqa, piqa, siqa, hellaswag, winogrande
|   │   │   ├── adapter_config.json
|   │   │   ├── adapter_model.bin

```
#### Second-stage
```bash
cd second_stage
python main.py
```
The final result will be saved as a `.json` file in the current directory, with a random number as its filename prefix.  
The result will also be printed in the terminal.

### Auxiliary Information for Ablation Studies
1. Configuration file path: ```templates/mola.json```.
2. Second stage model loading: ```moe_peft/models``` **lines 767 to 768**.
3. Loss function calculation: ```moe_peft/models``` **lines 55 to 98**. You can complete the calculation of the final loss function by modifying this code.
4. Specify the number of datasets to load in the second phase: ```second_stage/moe_peft/qa_task.py``` **line 43**.
5. You may choose part of the dataset as the test set: ```moe_peft/evaluator.py``` **line 49**.

