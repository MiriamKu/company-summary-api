import requests

from fastapi import FastAPI
from langserve import add_routes

from langchain.agents import initialize_agent, Tool
from langchain.chat_models import AzureChatOpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

from langchain_core.runnables import RunnableLambda,RunnableConfig

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

from dotenv import load_dotenv

import os


load_dotenv()


os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGSMITH_API_KEY"] = os.getenv("LANGSMITH_API_KEY")
os.environ["LANGSMITH_PROJECT"] = "pr-weary-duster-48"

# הגדרת מודל Azure OpenAI
llm = AzureChatOpenAI(
    deployment_name="gpt-4.1",
    openai_api_key=os.getenv("OPENAI_API_KEY"),  # הכניסי את המפתח שלך כאן
    openai_api_base="https://azu-corp-it-prod-ai-corp-default.services.ai.azure.com/",
    api_version="2024-12-01-preview",
    temperature=0.3
)

# פונקציה שמבצעת חיפוש ב-SerpApi תוך עקיפת אימות SSL
def serpapi_search(query: str) -> str:
    url = "https://serpapi.com/search"
    params = {
        "q": query,
        "api_key": os.getenv("SERPAPI_API_KEY")
    }
    response = requests.get(url, params=params, verify=False)  # עקיפת SSL
    data = response.json()

    # מחזיר את התקציר של התוצאה הראשונה אם קיימת
    if "organic_results" in data and len(data["organic_results"]) > 0:
        return data["organic_results"][0].get("snippet", "No snippet found.")
    else:
        return "No results found."

# הגדרת הכלי לחיפוש
search_tool = Tool(
    name="Google Search",
    func=serpapi_search,
    description="Searches the web for company information"
)

# הגדרת הסוכן
agent = initialize_agent(
    tools=[search_tool],
    llm=llm,
    agent_type="zero-shot-react-description",
    verbose=True,
    handle_parsing_errors=True
)

# תבנית לסיכום מידע על חברה
template = """
You are given raw information about a company called {company_name}.
Please organize the information into the following categories:
1. Latest Developments
2. Executive Leadership
3. Financial Results & Outlook
4. Product Offerings & Customer Profile
5. Market Position & Competitors
6. SWOT Analysis
7. Engagement Playbook

Raw Information:
{raw_info}

Organized Summary:
"""

# יצירת אובייקט Prompt
prompt = PromptTemplate(
    input_variables=["company_name", "raw_info"],
    template=template
)

# יצירת שרשרת סיכום
categorization_chain = LLMChain(
    llm=llm,
    prompt=prompt
)



# פונקציה ליצירת PDF מהסיכום
def generate_pdf(text, filename="company_summary.pdf"):
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4
    text_object = c.beginText(1 * inch, height - 1 * inch)
    text_object.setFont("Helvetica", 11)

    for line in text.split('\n'):
        if text_object.getY() < 1 * inch:
            c.drawText(text_object)
            c.showPage()
            text_object = c.beginText(1 * inch, height - 1 * inch)
            text_object.setFont("Helvetica", 11)
        text_object.textLine(line)

    c.drawText(text_object)
    c.save()
    return filename




# פונקציה שמריצה את הסוכן ומחזירה סיכום
def get_company_insights(company_name: str) -> str:
    search_query = f"{company_name} company profile"
    raw_info = agent.run(search_query)
    categorized_info = categorization_chain.run(
        company_name=company_name,
        raw_info=raw_info
    )
    return categorized_info

# הפיכת הפונקציה ל־Runnable
company_chain = RunnableLambda(get_company_insights)



# יצירת אפליקציית FastAPI עם LangServe
app = FastAPI()
add_routes(app, company_chain, path="/company-summary")

# הרצה מקומית
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
