from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# from langchain_openai import ChatOpenAI
from langchain_openai import AzureChatOpenAI
import os

load_dotenv()

def main():
    print("Hello from langchain-course!")

    information = """
    Madhava Reddy is the founder of HTC Global Services, a global IT Company. From simple beginnings as a Michigan corporation established in 1990, Madhava’s guidance, leadership, and vision has led the company to grow exponentially with global presence across several different countries. His vision for the organization is driven by the ideology to build an organization committed to its values and guided by its relationships with all stakeholders; believing that our success is driven by the success of our clients and employees. He is credited for having created an enterprise with strong industry alliances, providing world-class technology expertise hand-in-hand with rich industry knowledge, establishing HTC Global Services as a Technology Partner of choice.

    Born in Chittoor, Andhra Pradesh, India, Madhava is a CPA and received his bachelor’s degree from Sri Venkateswara University, India and later received his second bachelor’s degree and master’s degree from Walsh College, Troy, Michigan. Believing in the importance of a good education, Madhava has established HTC Training Centers in Chennai, India, and continues to support the ongoing training of our employees as the IT industry evolves. He has also served as a Trustee for various educational endeavors in the USA and India, most recently at Walsh College for over ten years, and at Lalaji Omega International School, Chennai.
    """
    
    summary_template = """
    given the information {information} abouve a person I want you to create:
    1. A short summary
    2. Two interesting facts about them
    """
    
    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )
    
    # temp(0 to 0.3) more deterministic better for summaries and above it becomes creative
    # llm = ChatOpenAI(temperature=0, model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"), api_key=os.getenv("OPENAI_API_KEY"))
    llm = AzureChatOpenAI( 
                          azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"), 
                          azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
                          api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                          api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
                          temperature=0
                          )
    
    # LangChain Expression Language (LCEL) - joining one response with llm to make it runnable object
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information})
    print(response.content)
    
if __name__ == "__main__":
    main()
