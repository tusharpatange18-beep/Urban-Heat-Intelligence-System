import requests
for start, end in [('2023-01-01','2023-02-01'), ('2023-01-01','2023-04-01'), ('2023-01-01','2023-03-01')]:
    url = (
        'https://archive-api.open-meteo.com/v1/archive?latitude=19.076&longitude=72.8777'
        f'&start_date={start}&end_date={end}&daily=temperature_2m_mean,precipitation_sum'
        '&timezone=UTC'
    )
    r = requests.get(url, timeout=60)
    print(start, end, r.status_code)
    print(r.text[:200])
    print('---')
