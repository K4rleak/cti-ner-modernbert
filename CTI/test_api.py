import requests

url = "http://localhost:8000/analyze"
data = {
    "text": "APT29 used Cobalt Strike against NATO infrastructure in Germany."
}

response = requests.post(url, json=data)
print(response.json())