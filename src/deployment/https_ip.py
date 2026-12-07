"""HTTPS for the app (MS5): the global static IP of the GKE Ingress (src/deployment/k8s/frontend-https.yaml).

The app's domain is <ip with dashes>.sslip.io, so no DNS zone is needed; the Google-managed certificate is requested
by the ManagedCertificate object in Kubernetes, not here. Imported by __main__.py.
"""

import pulumi
import pulumi_gcp as gcp

project = pulumi.Config("gcp").require("project")

https_ip = gcp.compute.GlobalAddress(
    "frontend-https-ip",
    name="researchpulse-https",
    # the address was first created with gcloud (2026-12-07); the first `pulumi up` adopts it instead of failing
    opts=pulumi.ResourceOptions(import_=f"projects/{project}/global/addresses/researchpulse-https"),
)

pulumi.export("https_ip", https_ip.address)
pulumi.export("app_https_url", https_ip.address.apply(lambda ip: f"https://{ip.replace('.', '-')}.sslip.io"))
