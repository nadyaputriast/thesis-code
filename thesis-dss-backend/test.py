from app.services.fahp_service import FAHPService

result = FAHPService.run_full_pipeline()
print("Weights:", result["weights_dict"])
print("Vector:", result["vikor_weight_vector"])
print("Labels:", result["criteria_labels"])
print("Sum:", sum(result["vikor_weight_vector"]))