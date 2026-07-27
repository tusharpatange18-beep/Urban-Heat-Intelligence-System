import requests
url = 'https://archive-api.open-meteo.com/v1/archive?latitude=19.076&longitude=72.8777&start_date=2023-01-01&end_date=2023-01-02&daily=temperature_2m_mean&timezone=UTC'
r = requests.get(url, timeout=60)
print(r.status_code)
print(r.text[:1000])
