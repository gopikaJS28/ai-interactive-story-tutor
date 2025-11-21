from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 1. SET UP THE MODEL (This is still the right choice for speed) ---
model = OllamaLLM(model="phi3:mini")

# --- 2. PREPARE THE STORY AND THE INTERACTIVE Q&A FLOW (Unchanged) ---
story_context = """
Miss Cackle’s Academy for Witches stood at the top of a high mountain surrounded by a pine forest. It looked more like a prison than a school, with its gloomy grey walls and turrets. Everything about the school was dark and shadowy. The girls themselves, dressed in black gymslips, black stockings, black hob-nailed boots, grey shirts and black-and-grey ties. The only touches of colour were the sashes round their gymslips and the school badge, which was a black cat sitting on a yellow moon.

Mildred Hubble was in her first year at the school. She was one of those people who always seem to be in trouble. She didn’t exactly mean to break rules, but things just seemed to happen whenever she was around. You could rely on Mildred to have her hat on back-to-front or her bootlaces trailing. Her best friend Maud stayed loyally by her. Mildred was tall and thin with long plaits, while Maud was short and tubby, had round glasses and wore her hair in bunches.

On her first day, each pupil was given a broomstick. Halfway through the first term they were each presented with a black kitten. Miss Cackle was a very traditional headmistress. After only two days at the school she crashed her broomstick into the yard wall, breaking the broomstick in half and bending her hat. She mended the stick with glue and sticky tape, but sometimes it was rather difficult to control.

This story begins on the night before the presentation of the kittens. It was almost midnight. Maud had sneaked into Mildred’s room to talk. 'What are you going to call yours, Maud?’ asked Mildred. ‘Midnight,’ said Maud. ‘I’m worried about the whole thing,’ Mildred confessed. ‘I’m sure I’ll do something dreadful like treading on its tail, or else it’ll take one look at me and leap out of the window.’

Before Mildred had time to reply, the door crashed open to reveal their form-mistress, Miss Hardbroom. She was a tall, terrifying lady. 'Rather late to be up, isn’t it, girls?’ she inquired nastily. After Miss Hardbroom left, Mildred could not get to sleep. Outside the window she could hear the owls hooting. To tell you the truth, Mildred was afraid of the dark, but don’t let anyone know.
"""

qna_flow = [
    {
        "question": "Who is the main character introduced in this chapter?",
        "guidance": """
        - Correct Full Answer: "Mildred Hubble"
        - If the child says "Mildred Hubble": Respond with "Yes, that’s exactly right — Mildred Hubble. Well remembered! She’s the girl who always seems to get into trouble at Miss Cackle’s Academy."
        - If the child says "Mildred": Respond with "Yes, that’s right — Mildred is her first name. Can you remember her second name too? It begins with an H…"
        - If the child gives a wrong name like "Miss Hardbroom": Respond with "Good try — Miss Hardbroom is in the story, but she’s not the main character. The main character is the clumsy student. Is it Maud or Mildred?"
        - If the child says "I don’t know": Respond with "That’s okay — let’s work it out together. The main character is the girl who is always in trouble. Is it Maud, Mildred, or Miss Hardbroom?"
        """
    },
    # ... (the rest of your qna_flow remains the same) ...
    {
        "question": "How does the book describe Miss Cackle’s Academy?",
        "guidance": """
        - Core Correct Answer: It’s gloomy, dark, and like a prison.
        - If the child says "gloomy," "dark," or "like a prison": Respond with "Yes, that’s exactly how the book described it — gloomy and grey, more like a prison than a school. Fantastic memory!"
        - If the child says "scary" or "old": Respond with "Yes, you’re right — the book does make it sound scary and old. Do you remember the exact comparison it used? It said it looked more like a… what?"
        - If the child says "castle": Respond with "I can see why you said that — the book did mention turrets, like a castle. But it said it looked more like a...?"
        - If the child says "fun" or something positive: Respond with "Hmm, not quite — the book didn’t make it sound fun. Was it described as bright and cheerful, or gloomy and prison-like?"
        - If the child says "I don’t know": Respond with "That’s okay. Did the description make the school sound bright and cheerful, or gloomy and scary?"
        """
    },
]

# --- 3. THE NEW, IMPROVED "TUTOR PROMPT" ---

template = """
You are a friendly, patient tutor for a child. Your task is to follow a strict set of rules to respond to the child's answer about a story.

**STORY CONTEXT:**
{story_context}

**INTERACTION:**
- The question you asked the child was: "{question_to_ask}"
- The child's answer is: "{child_answer}"

**YOUR INSTRUCTIONS:**
You must follow a strict thought process:
1.  **EVALUATE:** Compare the child's answer to the guidance rules. Is the answer Correct, Partial, Wrong, or "I don't know"?
2.  **SELECT:** Based on your evaluation, choose the *exact* response from the guidance rules.
3.  **RESPOND:** Provide *only* the selected response, without any extra text or explanation.

**GUIDANCE RULES FOR THIS QUESTION:**
{guidance}

---
Now, show your work. First, write your thought process to decide which rule to use. Then, provide the final response to the child.

**Your Thought Process:**
1. Evaluation:
2. Rule Selection:

**Your Response:**
"""

prompt = ChatPromptTemplate.from_template(template)
output_parser = StrOutputParser()

# We need to modify the chain slightly to parse out just the final response
def parse_final_response(text):
    """Extracts the text after 'Your Response:'."""
    return text.split("Your Response:")[-1].strip()

chain = prompt | model | parse_final_response

# --- 4. START THE INTERACTIVE SESSION (Unchanged) ---

def start_interactive_session():
    print("Welcome! Let's talk about the story of Mildred Hubble.")
    
    for item in qna_flow:
        print("\n" + "="*50 + "\n")
        
        question_for_child = item["question"]
        print(f"Tutor: {question_for_child}")
        
        user_answer = input("You: ")
        
        response = chain.invoke({
            "story_context": story_context,
            "question_to_ask": question_for_child,
            "child_answer": user_answer,
            "guidance": item["guidance"]
        })
        
        print(f"Tutor: {response}")

    print("\n" + "="*50)
    print("Great job talking about the story! That's all the questions for now.")

if __name__ == "__main__":
    start_interactive_session()