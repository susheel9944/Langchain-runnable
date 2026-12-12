from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence

load_dotenv()

prompt = PromptTemplate(
    template='write a joke about {topic}',
    input_variables=['topic']
)

model =  ChatOpenAI(
     model="gpt-4o-mini",
     temperature=0.7
)

parser = StrOutputParser()

prompt2 = PromptTemplate(
    template='Explain the following joke - {text}',
    input_variables=['text']
)

chain = RunnableSequence(prompt, model, parser, prompt2 , model, parser)

final_result = chain.invoke({'topic':'AI'})

print(final_result)