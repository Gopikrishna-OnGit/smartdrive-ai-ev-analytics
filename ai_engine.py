def ai_reasoning_engine(eff, speed, current, temp, driver):

    causes = []
    actions = []

    if eff < 50:
        causes.append("low powertrain efficiency")
    if current > 80:
        causes.append("high battery current draw")
    if speed > 90:
        causes.append("high cruising speed")
    if temp > 40:
        causes.append("high battery temperature")
    if driver == "Aggressive":
        causes.append("aggressive driving behaviour")

    if "high battery current draw" in causes:
        actions.append("reduce sudden acceleration")
    if "high cruising speed" in causes:
        actions.append("maintain speed between 50–70 km/h")
    if "high battery temperature" in causes:
        actions.append("allow battery cooling")
    if driver == "Aggressive":
        actions.append("drive more smoothly")

    if not actions:
        actions.append("continue current efficient driving pattern")

    explanation = (
        "Efficiency is affected due to "
        + ", ".join(causes)
        + "."
    )

    recommendation = (
        "AI suggests to "
        + " and ".join(actions)
        + "."
    )

    return explanation, recommendation
