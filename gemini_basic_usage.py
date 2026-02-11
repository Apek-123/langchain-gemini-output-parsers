from google import genai

client = genai.Client(api_key="AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho")

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Explain computer networks in simple terms"
)

print(response.text)
