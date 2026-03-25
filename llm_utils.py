import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def build_prompt(content, query):
    return f"""
        You are a research assistant.

        Use ONLY the research paper content below to answer the question.

        Rules:
        - Do not use outside knowledge.
        - If the answer is not found in the content, say: "Not found in the retrieved papers."
        - Write the response in simple language.
  
        Answer:
        Give a short direct answer.

        Explanation:
        Explain the concept clearly in simple terms.

        Key Idea:
        Summarize the main takeaway in one or two lines.

        Relevant Paper(s):
        Mention the paper title(s) that support the answer.


        Content:
        {content}

        Question:
        {query}
        """


def ask_gemini(content, query):
    prompt = build_prompt(content, query)

    response = gemini_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            temperature=0.3
        ),
    )

    return response.text


def ask_groq(content, query):
    prompt = build_prompt(content, query)

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content