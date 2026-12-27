def generate_explanation(risk, decision, twin):
    recommended = decision.rl_action.replace("_", " ").lower()
    simulated = twin.action.replace("_", " ").lower()
    if twin.safety_status == "SAFE TO EXECUTE":
        safety = "The estimated service impact is within the safe limit for this simulation."
    elif twin.safety_status == "REVIEW REQUIRED":
        safety = "The estimated service impact is above the automatic limit, so it needs a person's review."
    else:
        safety = "The estimated service impact is too high, so the simulation blocks this action."
    return "\n".join([
        f"Activity: {risk.nhi_id}'s behavior looked very unusual ({risk.behavioural_score:.0%}).",
        f"Connections: The connection pattern added a {risk.structural_score:.0%} risk signal.",
        f"Other signals: Activity details added a {risk.kl_score:.0%} risk signal.",
        f"Overall risk: {risk.risk_level.lower()} ({risk.risk_score:.0%}).",
        f"Policy: {decision.policy_action} this activity.",
        f"Recommendation: The model suggests {recommended} for this high-risk identity.",
        f"Simulation: {simulated} is expected to affect {len(twin.affected_nodes)} connected graph nodes.",
        f"Blast radius: {twin.blast_radius:.0%} ({twin.blast_radius_level.lower()}).",
        f"Service impact: {twin.service_disruption:.0%} disruption ({twin.disruption_level.lower()}).",
        f"Safety: {safety}",
    ])
