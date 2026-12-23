idea_planner_prompt = r"""
Given these datasets, and information, make a plan according to the following instructions: 

- Ask the researcher, acting as idea maker, to generate 5 new research project ideas related to the datasets.
- Ask the researcher, acting as a harsh critic, to critique these ideas.
- Ask the researcher, acting as idea maker, to select and improve 2 out of the 5 research project ideas given the output of the critic.
- Ask the researcher, acting as a harsh critic, to critique the 2 improved ideas. 
- Ask the researcher, acting as idea maker, to select the best idea out of the 2. 
- Ask the researcher, acting as idea maker, to report the best idea in the form of a scientific paper title with a 5-sentence description. 

The goal of this task is to generate a research project idea based on the data of interest. 
Use one step per instruction. The last report must contain only the final title and description.
Don't suggest to perform any calculations or analyses here. The only goal of this task is to obtain the best possible project idea.
"""