import ee


print("=" * 70)
print("GOOGLE EARTH ENGINE AUTHENTICATION")
print("=" * 70)


# Authenticate
ee.Authenticate()


# Initialize
ee.Initialize(
    project="uhia-mumbai-analytics"
)

print("\nEarth Engine Connected Successfully ✓")