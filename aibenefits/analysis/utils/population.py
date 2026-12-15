"""US population figures that scale the survey's shares to national counts.

Shared by adoption_benefits (the national positive effects and usefulness) and
composite_index (the reweighting benchmarks), so both use the same number of US users.
"""

US_ADULTS_M = 271.5  # US adults, millions (Census)
# Share of US adults who use AI chatbots (Pew ATP W187, February 2026, CHATUSEMOD)
CHATBOT_USE_RATE = 0.49
US_USERS_M = US_ADULTS_M * CHATBOT_USE_RATE  # US adult chatbot users, millions
