# Astrological Insight Generator

A service that takes a user's **birth details** (name, date, time, and location of birth) and returns a **personalized daily astrological insight** using a combination of **zodiac logic, RAG, embeddings, and Gemini LLM**.

## Setup Instructions

1. Clone the GitHub repository and install the requirements from requirements.txt.

2. Set up environment variables GOOGLE_API_KEY and HF_API_KEY and create .env file in the project root.

3. Run the FastAPI server "uvicorn main:app --reload --port 8000" in the terminal.

4. Test the API using Postman or curl.
   Endpoint: POST /predict

Sample 1: 

Curl Command:

curl --location 'http://127.0.0.1:8000/predict' \
--header 'Content-Type: application/json' \
--data '{
    "name": "Ritika",
    "birth_date": "1995-08-20",
    "birth_time": "14:30",
    "birth_place": "Jaipur, India",
    "language": "en"
}'

Sample 1  Input: 

{
    "name": "Ritika",
    "birth_date": "1995-08-20",
    "birth_time": "14:30",
    "birth_place": "Jaipur, India",
    "language": "en"
}

Sample 1 Output:

{
    "zodiac": "Leo",
    "insight": "Hello Ritika, as a Leo, today is your day to shine! Embrace the spotlight and let your confidence lead the way. You may find joy in inspiring others with your natural leadership abilities.",
    "language": "en"
}


Sample 2:

Curl Command:

curl --location 'http://127.0.0.1:8000/predict' \
--header 'Content-Type: application/json' \
--data '{
    "name": "Ritika",
    "birth_date": "1995-08-20",
    "birth_time": "14:30",
    "birth_place": "Jaipur, India",
    "language": "hi"
}'


Sample 2  Input: 

{
    "name": "Ritika",
    "birth_date": "1995-08-20",
    "birth_time": "14:30",
    "birth_place": "Jaipur, India",
    "language": "hi"
}

Sample 2 Output:

{
    "zodiac": "Leo",
    "insight": "नमस्ते, एक सिंह के रूप में, आज आपका दिन चमक रहा है! आपकी प्रकृति को व्यक्‍त करने के अवसर और भरोसे के साथ नेतृत्व करने के अवसर. आप अपने चारों ओर के लोगों को प्रेरणा और पूर्ति प्राप्त करेंगे.",
    "language": "hi"
}


5. Used "gemini-2.0-flash" from Google Gemini, an open source LLM model to generate personalized, natural language output.

6. Used "all-MiniLM-L6-v2" Hugging face embedding model for embedding the chunks.

7. Designed a simple RAG system, created a data source insights.txt, performed chunking, embedded the data and stored in InMemory Chroma DB.

8. Also, performed language translation using "Helsinki-NLP/opus-mt-en-hi" from HuggingFace, that translates the output from the Gemini model into the language passed in request body.

9. Used FastAPI, to expose the endpoint.