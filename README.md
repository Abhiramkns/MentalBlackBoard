# MentalBlackboard : Evaluating Spatial Visualization Via Mathematical Transformations

---
Spatial visualization is the mental ability to imagine, transform, and manipulate the spatial charac-
teristics of objects and actions. This intelligence is a part of human cognition where actions and
perception are connected on a mental level. Although it plays a significant role in mathematical thinking, its eval-
uation in state-of-the-art vision-language models (VLMs) remains relatively underexplored.
In response to this challenge, we introduce MentalBlackboard: an open-ended spatial visualization benchmark that
employs Paper Folding Test (PFT) within two core tasks: prediction and planning. Prediction integrates PFT to rotation transformations
and implements a folding-unfolding strategy for the solution. The planning task aims to interpret the final unfolded paper and determine the folds and
initial holes to reach the identical result. Both tasks require visual perception to understand the concept, visuospatial
working memory to track multiple folds and punches while processing, sequential reasoning to understand the ordered
folds/unfolds, and spatial visualization to imagine and manipulate objects. 

---

## Prediction
Predict the final hole configuration after unfolding, given the folding sequence and initial hole properties.

## 💡 Highlights  
- 🔥 **Multiple Tasks with 3D Dimension**: MentalBlackboard utilizes spatial visualization PFT tasks in an interactive 3D environment, incorporating animated objects to support two distinct problems: planning and prediction.
- 🔥 **Open-ended Evaluation**: Departing from iother patial visualization tasks rely on multiple-choice formats, which reveals only accuracy and does not elucidate the reasons for incorrect response, MentalBlackboard applies open-ended evaluation with the multi-step approach by comparing the results with ground truth values at each step.
- 🔥 **Automated Pipeline**: Unlike static datasets, the dynamic structure of the MentalBlackboard creation process enables a large-scale dataset of over 12,000 unique configurations without implementing rotations, offering a scalable and adaptable evaluation platform. 
- 🔥 **Rule-Based Transformations**: MentalBlackboard contains symmetry and rotation transformations that define rule-governed spatial manipulations and support systematic reasoning processes.
---

##  MentalBlackboard Benchmark

MentalBlackboard is built with an automated, physically grounded pipeline based on a 3D paper-folding and hole-punching simulation (VPython). Folding, rotation, punching, and unfolding are executed under strict physical constraints to avoid deformation or self-intersection, and the paper is discretized into triangular regions to support diagonal and multi-stage folds.

## Results
We evaluate state-of-the-art Vision-Language Models in a zero-shot setting across video-, image-, and text-based prediction tasks and 2D planning tasks. Performance is measured using Exact Match and a custom Partial Accuracy metric designed for open-ended spatial predictions. The prediction task evaluation results are provided in the table below.

## Repository Structure

```text
MentalBlackboard/
├── artifacts/                 # Local generated archives and outputs
├── data/                      # Benchmark metadata
├── mentalblackboard/
│   ├── evaluation/            # Model runners and result conversion
│   ├── generation/            # Dataset generation and media rendering
│   └── scoring/               # Task-specific scoring utilities
├── open_source_evals/         # Standalone open-source evaluation scripts
├── scripts/                   # Standalone/local helper scripts
├── paper_structure.png
├── pyproject.toml
└── README.md
```

## 🔧 Usage 
<!--
### Installation
```bash
conda create --name mbb python=3.10
conda activate mbb

git clone <anonymous-repository-url>
cd mentalblackboard
pip install -r requirements.txt
```
-->
### Benchmark

The MentalBlackboard dataset can be loaded from an anonymous dataset repository. Replace `<dataset-repo>` with the repository identifier provided with the submission.
```bash
from datasets import load_dataset
mbb_planning = load_dataset("<dataset-repo>", "planning")
mbb_prediction = load_dataset("<dataset-repo>", "prediction")
print(mbb_prediction["train"][0])
print(mbb_planning["train"][0])
```

### Dataset Generation

#### Prediction and Planning
To generate MentalBlackboard prediction and planning questions, run the generation module, which supports dataset creation for both tasks. Since prediction is the reverse process of planning, a single unified format is sufficient to generate data for both. You'll need to select the structure_group (how many folds and whether to include rotation), then enter the number of cases you'd like to generate. **The structure configuration includes one_step, two_step, three_step, four_step, two_step_with_rotation, three_step_with_rotation, four_step_with_rotation, five_step_with_rotation, and six_step_with_rotation.** 

After the run completes, three folders will be created to store the outputs: **folding_frames**, **unfolding_frames**, and **prediction_results**, which contain the folding frames, unfolding frames, and final result images, respectively. The corresponding metadata will be saved in **MentalBlackboard_Prediction_Data.json**.

**Note: The system captures frames by taking screenshots. Please ensure that only the animation is visible on the screen and avoid using or switching to other applications during the process.**

Run the script using the following command:
```bash
python -m mentalblackboard.generation.animate prediction <structure_group> <count>
```

#### Create Video
To create the video from the generated folding and unfolding frames, run the command below:
```bash
python -m mentalblackboard.generation.animate create_video
```
Two folders will be created to store the output videos: **folding_videos** and **unfolding_videos**.

#### Image - Text Mapping
To generate the image and text representations of the task, run the following command and provide the metadata JSON file as a parameter:

```bash
python -m mentalblackboard.generation.img_text_map <json_file_path>
```
Both image and text results will be saved under the **img_text_outputs** folder.

### Model Evaluation

To evaluate models on MentalBlackboard, we provide scripts that load the dataset and perform evaluation for the specified model. The model processes the input data, generates outputs, and saves the results in a JSON file. **Supported models for multimodal inputs: Qwen/Qwen2.5-VL-7B-Instruct, llava-hf/llava-onevision-qwen2-0.5b-ov-hf, and google/gemma-3-4b-it** 

#### Prediction
Run the script using the following command:
```bash
python -m mentalblackboard.evaluation.run_MentalBlackboard_prediction --model <model_id> --dataset <dataset-repo>
```
#### Planning
Run the script using the following command:
```bash
python -m mentalblackboard.evaluation.run_MentalBlackboard_planning --model <model_id> --dataset <dataset-repo>
```
Since planning tasks may have multiple valid solutions, we validate the model’s output by replaying it in the animation and verifying that it produces the correct final result. You need to enter the model's output as input_file parameter. The animation output will be saved to a file named **model_name_planning_results.json**. To run the animation for the planning task, follow the command: 
```bash
python -m mentalblackboard.generation.animate planning <input_file>
```
After running the animation, the model’s output must be compared against the ground-truth metadata. To perform the comparison, run the following command:
```bash
python -m mentalblackboard.scoring.planning_scoring <ground_truth_json> <model_result_json>
```
Example: python -m mentalblackboard.scoring.planning_scoring PFHP_Planning_Data.json Qwen_Qwen2.5-VL-7B-Instruct_planning_results.json

## Citation  

```
Citation information will be added after the anonymous review period.
```
