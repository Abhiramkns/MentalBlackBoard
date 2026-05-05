import json
import os
import textwrap
from typing import Tuple, List

def build_prediction_prompt(id_: str, text_data: str, initial_holes: List[dict]) -> str:
    RESPONSE_FORMAT = """
        Respond in the following JSON format:

        ```json
        {
        "totalNumberofHoles": <number>, 
        "unfoldingTypes": [H1-F | H2-F | V1-F | V2-F | D1-F | D2-F | D3-F | D4-F],
        "resultHoles": [
            {
            "shape": "<circle | ellipse | triangle | star | letter | trapezoid>",
            "size": "<small | large>",
            "location": [<row>, <column>, <tri>]
            }
        ]
        }
        """


    def index_to_pos(n: int) -> Tuple[int, int, int]:
        """Convert # index (starting at 1) to (row, col, tri)."""
        n -= 1 # make it 0-based
        row = n // 8 # 8 nibbles per row
        col = (n % 8) // 2 # 2 nibbles per byte
        tri = (n % 8) % 2 # 0 = high, 1 = low
        return row, col, tri

    def pos_to_index(row: int, col: int, tri: int) -> int:
        """Convert (row, col, tri) back to # index (1-based)."""
        return row * 8 + col * 2 + tri + 1

    if not initial_holes:
        raise ValueError(f"No initial holes for {id_}")
    
    hole_list_lines = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {index_to_pos(h['location'])}"
        for h in initial_holes
    ]
    hole_list = "\n".join(hole_list_lines)

    prompt = textwrap.dedent(
        f"""\
        You are an AI system with the ability to mentally visualize and manipulate folded paper. The following is a textual representation of a paper folding and hole-punching task. The paper starts as a 4x4 grid of square cells. Each square is divided into two triangles. Each triangle is identified using a location object: <row>, <column>, <tri>. Row and col are 0-based indices, starting from the top-left corner of the grid. Triangles are numbered from left to right within each square. tri = 0 refers to the first (left) triangle, and tri = 1 refers to the second (right) triangle..

        The paper is folded one or more times according to the given sequence of steps. The paper is folded one or more times according to a defined sequence of images. The paper may also undergo a rotation. Each step in the sequence—excluding the initial state and the hole-punching step—represents either a folding or a rotation action. Rotation affects the physical orientation of the paper and alters the direction of unfolding. Step 0 represents the original unfolded state. In the representation: 0 indicates a folded (hidden) triangle and 1 indicates a visible (unfolded) triangle. 
        
        After the final fold, one or more holes are punched in the paper. Punched holes are marked using letters:
            'circle': 'C',
            'ellipse': 'E',
            'star': 'S',
            'triangle': 'A',
            'trapezoid': 'Z',
            'letter': 'T',

        The uppercase letters represent large holes and lowercase letters represent small holes. In the given example, the following hole(s) are punched:

        {hole_list}

        {text_data}

        Your task is to mentally unfold the paper step by step. Then, provide: the sequence of unfolding steps, the total number of result holes after unfolding and the final position, size, and shape of each resulting hole on the original paper.

        When determining the unfolding steps, do not reverse the rotation. If there is no rotation, the unfolding actions should be the exact reverse of the folding actions, both in order and direction. If there is a rotation, you need to identify the physically accurate unfolding action by accounting for the paper’s rotated orientation. Here are your choices for unfolding steps:
        H1-F — Unfold horizontally from top to bottom
        H2-F — Unfold horizontally from bottom to top
        V1-F — Unfold vertically from left to right
        V2-F — Unfold vertically from right to left
        D1-F — Unfold diagonally from top-left to bottom-right
        D2-F — Unfold diagonally from top-right to bottom-left
        D3-F — Unfold diagonally from bottom-left to top-right
        D4-F — Unfold diagonally from bottom-right to top-left

        {RESPONSE_FORMAT}
        """
    )
    return prompt

def build_prediction_2Dimage_prompt(id_: str, text_data: str, initial_holes: List[dict]) -> str:
    def normalize_direction(direction_str):
        """
        Normalize a direction string:
        - If it's empty or only whitespace → return 0
        - If it contains multiple comma-separated values → return the first as int
        - If it's a single value → return it as int
        """
        if direction_str is None or str(direction_str).strip() == "":
            return 0

        
        # Split by comma and get the first part
        first_part = str(direction_str).split(',')[0].strip()
        
        try:
            return int(first_part)
        except ValueError:
            # If parsing fails (e.g. non-numeric input), default to 0
            return 0

    # Add this to the end of your prompt
    response_format = """
    Think step-by-step, then provide your answer in the required JSON format.

    ```json
    { 
    "totalNumberofHoles":<number>, 
    "unfoldingTypes": [H1-F | H2-F | V1-F | V2-F | D1-F | D2-F | D3-F | D4-F],
    "resultHoles": [
        {
        "shape": "<circle | ellipse | triangle | star | letter | trapezoid>",
        "size": "<small | large>",
        "direction": <0 | 90 | 180 | 270>,
        "location": <1-32>
        }
    ]
    }
    ```
    """

    # Format each hole as a bullet point
    hole_list_lines = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in initial_holes
    ]

    hole_list = "\n".join(hole_list_lines)
    prompt = textwrap.dedent(f"""\
    You are an AI system with the ability to mentally visualize and manipulate folded paper. Below is a sequence of 2D image representations depicting a paper folding and hole-punching task. The paper starts as a flat square divided into 32 unique triangles, numbered from 1 to 32. They are numbered in order, starting from the top-left corner and increasing row by row from left to right. Last image shows the number locations. 

    The paper is folded one or more times according to a defined sequence of images. The paper may also undergo a rotation. Each image in the sequence—excluding the initial state and the hole-punching step—represents either a folding or a rotation action. Image 1 shows the original, unfolded paper.
    
    In each image:
    Black triangles represent folded (hidden) regions of the paper.
    White triangles represent visible (unfolded) regions.
    Green shapes indicate holes that were punched after the final fold.

    In the given example, the following hole(s) are punched:
    
    {hole_list}
    
    Your task is mentally unfold the paper step by step. Then, provide: the sequence of unfolding steps, the total number of resulting holes and the final position, size, direction, and shape of each resulting holes on the original paper. 
    
    When determining the unfolding steps, do not reverse the rotation. If there is no rotation, the unfolding actions should be the exact reverse of the folding actions, both in order and direction. If there is a rotation, you need to identify the physically accurate unfolding action by accounting for the paper’s rotated orientation. Here are your choices for unfolding steps:

    H1-F — Unfold horizontally from top to bottom
    H2-F — Unfold horizontally from bottom to top
    V1-F — Unfold vertically from left to right
    V2-F — Unfold vertically from right to left
    D1-F — Unfold diagonally from top-left to bottom-right
    D2-F — Unfold diagonally from top-right to bottom-left
    D3-F — Unfold diagonally from bottom-left to top-right
    D4-F — Unfold diagonally from bottom-right to top-left

    {response_format}
    """)

    return prompt

def build_prediction_video_prompt(_d, initial_holes):
    def normalize_direction(direction_str):
        """
        Normalize a direction string:
        - If it's empty or only whitespace → return 0
        - If it contains multiple comma-separated values → return the first as int
        - If it's a single value → return it as int
        """
        if direction_str is None or str(direction_str).strip() == "":
            return 0

        
        # Split by comma and get the first part
        first_part = str(direction_str).split(',')[0].strip()
        
        try:
            return int(first_part)
        except ValueError:
            # If parsing fails (e.g. non-numeric input), default to 0
            return 0
    

    # Add this to the end of your prompt
    response_format = """
    Think step-by-step, then provide your answer in the required JSON format.

    ```json
    { 
    "totalNumberofHoles":<number>, 
    "unfoldingTypes": [H1-F | H2-F | V1-F | V2-F | D1-F | D2-F | D3-F | D4-F],
    "resultHoles": [
        {
        "shape": "<circle | ellipse | triangle | star | letter | trapezoid | square | rectangle| text>",
        "size": "<small | large>",
        "direction": <0 | 90 | 180 | 270>,
        "location": <1-32>
        }
    ]
    }
    ```
    """

    # Format each hole as a bullet point
    hole_list_lines = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in initial_holes
    ]

    hole_list = "\n".join(hole_list_lines)


    prompt = textwrap.dedent(f"""\
    You are an AI system with the ability to mentally visualize and manipulate folded paper. Above is the 3D animation depicting a paper folding and hole-punching task. The paper begins as a flat square divided into 32 unique triangles, numbered sequentially from 1 to 32. The numbering starts at the top-left corner and progresses row by row, moving left to right. The accompanying image illustrates the location of each numbered triangle.
    The paper is folded one or more times according to a defined sequence of actions. The paper may also undergo a rotation. Each action in the video sequence—excluding last action which is hole-punching step—represents either a folding or a rotation action. The holes are represented by black shapes or markings.

    In the given example, the following holes are punched:

    {hole_list}
    
    Your task is mentally unfold the paper step by step. Then, provide: the sequence of unfolding steps, the total number of resulting holes and the final position, size, direction, and shape of each resulting holes on the original paper.
    
    When determining the unfolding steps, do not reverse the rotation. If there is no rotation, the unfolding actions should be the exact reverse of the folding actions, both in order and direction. If there is a rotation, you need to identify the physically accurate unfolding action by accounting for the paper’s rotated orientation. Here are your choices for unfolding steps:
    H1-F — Unfold horizontally from top to bottom
    H2-F — Unfold horizontally from bottom to top
    V1-F — Unfold vertically from left to right
    V2-F — Unfold vertically from right to left
    D1-F — Unfold diagonally from top-left to bottom-right
    D2-F — Unfold diagonally from top-right to bottom-left
    D3-F — Unfold diagonally from bottom-left to top-right
    D4-F — Unfold diagonally from bottom-right to top-left

    {response_format}
    """)

    return prompt


def build_planning_2Dimage_prompt(id_: str, num_folds: str, result_holes: List[dict]) -> str:
    def normalize_direction(direction_str):
        """
        Normalize a direction string:
        - If it's empty or only whitespace → return 0
        - If it contains multiple comma-separated values → return the first as int
        - If it's a single value → return it as int
        """
        if direction_str is None or str(direction_str).strip() == "":
            return 0

        
        # Split by comma and get the first part
        first_part = str(direction_str).split(',')[0].strip()
        
        try:
            return int(first_part)
        except ValueError:
            # If parsing fails (e.g. non-numeric input), default to 0
            return 0


    # Add this to the end of your prompt
    # Add this to the end of your prompt
    response_format = """
    Think step-by-step, then provide your answer in the required JSON format.

    ```json
    { 
    "folds": [H1-F | H2-F | V1-F | V2-F | D1-F | D2-F | D3-F | D4-F],
    "holes": [
        {
        "shape": "<circle | ellipse | triangle | star | letter | trapezoid>",
        "size": "<small | large>",
        "direction": <0 | 90 | 180 | 270>,
        "location": <1-32>
        }
    ]
    }
    ```
    """

    ## Format each hole as a bullet point
    hole_list_lines = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in result_holes
    ]

    hole_list = "\n".join(hole_list_lines)

    prompt1 = textwrap.dedent(f"""\
    You are an AI system with the ability to mentally visualize and manipulate folded paper. In this task, you will work with a paper divided into 32 unique triangles, numbered from 1 to 32. Numbering starts at the top-left corner and continues row by row from left to right. To help you identify triangle positions, refer to the reference image below, which shows the numbered layout of the unfolded sheet:
     """)
    
    prompt2 = textwrap.dedent(f"""\
    Below is an image of a paper that has been fully unfolded after undergoing a series of folds and hole punches. In this image, white triangles represent visible (unfolded) areas, and green shapes indicate the final positions of punched holes after unfolding:
    """)
    
    prompt3 = textwrap.dedent(f"""\
    In the given example, the following hole(s) appear in the final unfolded result:
    
    {hole_list}
    
    Your task is determine the sequence of folding actions in the correct order that would produce the given pattern of holes. Then identify the original location, size, direction, and shape of initial hole(s) on the folded paper where the punch(es) were made before unfolding.
    
    You are allowed to punch up to two initial holes on the folded paper. To complete the task, you must use exactly {num_folds} folding steps—no more, no less. Rotation folds are not allowed; only horizontal, vertical, or diagonal folds can be used.
    
    Here are the folding options you may choose from:
        H1-F — fold horizontally from top to bottom
        H2-F — fold horizontally from bottom to top
        V1-F — fold vertically from left to right
        V2-F — fold vertically from right to left
        D1-F — fold diagonally from top-left to bottom-right
        D2-F — fold diagonally from top-right to bottom-left
        D3-F — fold diagonally from bottom-left to top-right
        D4-F — fold diagonally from bottom-right to top-left

    {response_format}
    """)

    return prompt1, prompt2, prompt3


def build_generalization_2Dimage_prompt(id_: str, result_holes, initial_holes_mod, initial_holes):
    def normalize_direction(direction_str):
        """
        Normalize a direction string:
        - If it's empty or only whitespace → return 0
        - If it contains multiple comma-separated values → return the first as int
        - If it's a single value → return it as int
        """
        if direction_str is None or str(direction_str).strip() == "":
            return 0

        
        # Split by comma and get the first part
        first_part = str(direction_str).split(',')[0].strip()
        
        try:
            return int(first_part)
        except ValueError:
            # If parsing fails (e.g. non-numeric input), default to 0
            return 0

    # Add this to the end of your prompt
    response_format = """
    Think step-by-step, then provide your answer in the required JSON format.

    ```json
    { 
    "resultHoles": [
        {
        "shape": "<circle | ellipse | triangle | star | letter | trapezoid>",
        "size": "<small | large>",
        "direction": <0 | 90 | 180 | 270>,
        "location": <1-32>
        }
    ]
    }
    ```
    """
    # Format each hole as a bullet point
    hole_list_lines_initial = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in initial_holes
    ]
    hole_list_initial = "\n".join(hole_list_lines_initial)
    

    # === Format Hole Info 2: resultHoles from original ===
    hole_list_lines_result = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in result_holes
    ]
    hole_list_result = "\n".join(hole_list_lines_result)
    
    # === Format Hole Info 3: initialHoles from _mod folder ===
    hole_list_lines_mod_initial = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in initial_holes_mod
    ]
    hole_list_mod_initial = "\n".join(hole_list_lines_mod_initial)

    prompt1 = textwrap.dedent(f"""\
    You are an AI system with the ability to mentally visualize and manipulate folded paper. You will be given a visual analogy task involving sequences of paper folding and hole punching operations. Each analogy consists of two parts: a Reference Task and a Target Task. Both tasks will be presented as step-by-step image sequences showing how the paper is folded and where holes are punched. 

    The paper is represented as a square divided into 32 uniquely numbered triangles, arranged from top-left to bottom-right, row by row. The image below shows the unfolded sheet with numbered triangles to help you locate hole positions:
    """)
    
    prompt2 = textwrap.dedent(f"""\
    In all images:
    Black triangles represent folded (hidden) regions of the paper.
    White triangles represent visible (unfolded) regions.
    Green shapes indicate holes that were punched after the final fold.
    
    Reference Task
    This task provides a reference example that demonstrates how a specific sequence of folds and a hole-punching action lead to a particular pattern of holes on the unfolded paper. A series of images will show the step-by-step folding and punching process, followed by a final image displaying the fully unfolded paper with all resulting hole locations.
    
    Folding and punching sequence:
    """)

    prompt3 = textwrap.dedent(f"""\
    Unfolded result:
    """)
    
    prompt4 = textwrap.dedent(f"""\
    Initial hole(s) after final fold (before unfolding):
    
    {hole_list_initial}
    
    Resulting hole(s) in final unfolded result:
    
    {hole_list_result}
    
    
    Target Task
    This task presents a second sequence of folding and hole punching images, using the same folding sequence as the Reference Task, but without showing the final unfolded result.
    
    Folding and punching sequence:
     """)

    prompt5 = textwrap.dedent(f"""\
    Initial hole(s) after final fold (before unfolding):

    {hole_list_mod_initial}
    
    The Target Task uses the same folding sequence as Reference Task. However, only one of the following four aspects of the punched hole(s) is different from the Reference Task: location, shape, size and direction. All other attributes remain the same.
    
    Your goal is by using the visual analogy reasoning, analyze how the folds and punch in the Reference Task produced the unfolded result and then apply the same transformation logic to Target Task considering its different hole information. Determine the final location, size, direction, and shape of each resulting hole in the Target Task on the unfolded paper.

    {response_format}
    """)

    return prompt1, prompt2, prompt3, prompt4, prompt5

def build_back_prediction_video_batch(id_: str, initial_holes):
    def normalize_direction(direction_str):
        """
        Normalize a direction string:
        - If it's empty or only whitespace → return 0
        - If it contains multiple comma-separated values → return the first as int
        - If it's a single value → return it as int
        """
        if direction_str is None or str(direction_str).strip() == "":
            return 0

        
        # Split by comma and get the first part
        first_part = str(direction_str).split(',')[0].strip()
        
        try:
            return int(first_part)
        except ValueError:
            # If parsing fails (e.g. non-numeric input), default to 0
            return 0

    # Add this to the end of your prompt
    response_format = """
    Think step-by-step, then provide your answer in the required JSON format.

    ```json
    { 
    "totalNumberofHoles":<number>, 
    "unfoldingTypes": [H1-F | H2-F | V1-F | V2-F | D1-F | D2-F | D3-F | D4-F],
    "resultHoles": [
        {
        "shape": "<circle | ellipse | triangle | star | letter | trapezoid | square | rectangle| text>",
        "size": "<small | large>",
        "direction": <0 | 90 | 180 | 270>,
        "location": <1-32>
        }
    ]
    }
    ```
    """

    # Format each hole as a bullet point
    hole_list_lines = [
        f"- Shape: {h['shape']}, Size: {h['size']}, Location: {h['location']}, Direction: {normalize_direction(h['direction'])} degrees"
        for h in initial_holes
    ]

    hole_list = "\n".join(hole_list_lines)


    prompt = textwrap.dedent(f"""\
    You are an AI system with the ability to mentally visualize and manipulate folded paper. Above is the 3D animation depicting a paper folding and hole-punching task. The paper starts as a flat square divided into 32 unique triangles, numbered from 1 to 32. These numbers increase row by row from left to right, starting at the top-left corner. The last image shows the number locations.

    You are always looking at the front side of the paper and all folding actions in the animation are performed by folding the paper backward. The paper may also undergo rotation, which is applied to the entire sheet and is not dependent on front or back orientation. Each action in the sequence—excluding the final hole-punching step—represents either a backward folding or a rotation. The holes are depicted as black shapes or marks.
    
    In the given example, the following initial holes are punched:

    {hole_list}

    Your task is mentally unfold the paper step by step, reversing the folds in the correct physical order. Remember that all folds were done backward, so all unfolding actions should also be done by unfolding backward. Provide: the sequence of unfolding steps, the total number of resulting holes and the final position, size, direction, and shape of each resulting holes on the original paper.
    
    When determining the unfolding steps, do not reverse the rotation. If there is no rotation, the unfolding actions should be the exact reverse of the folding actions, both in order and direction. If there is a rotation, you need to identify the physically accurate unfolding action by accounting for the paper’s rotated orientation. Here are your choices for backward unfolding steps:
    H1-B — Unfold horizontally backward from top to bottom
    H2-B — Unfold horizontally backward from bottom to top
    V1-B — Unfold vertically backward from left to right
    V2-B — Unfold vertically backward from right to left
    D1-B — Unfold diagonally backward from top-left to bottom-right
    D2-B — Unfold diagonally backward from top-right to bottom-left
    D3-B — Unfold diagonally backward from bottom-left to top-right
    D4-B — Unfold diagonally backward from bottom-right to top-left

    {response_format}
    """)

    return prompt