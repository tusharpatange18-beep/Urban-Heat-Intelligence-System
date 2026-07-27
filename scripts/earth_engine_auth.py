import ee


print("=" * 70)
print("EARTH ENGINE AUTHENTICATION")
print("=" * 70)


ee.Authenticate()


ee.Initialize(
    project="uhia-mumbai-analytics"
)


print("\nGoogle Earth Engine Connected Successfully ✓")