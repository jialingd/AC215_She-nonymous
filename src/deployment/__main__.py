"""ResearchPulse infrastructure on GCP (MS5), as code with Pulumi.

Creates everything the Kubernetes deployment needs; the app itself (Deployments, Services) is applied by
scripts/deploy_k8s.sh from src/deployment/k8s/, by hand or by the CI deploy job on every merge to main.

  GKE Autopilot cluster "researchpulse"      Google manages nodes, scaling and upgrades; billed per pod
  regional static IP "researchpulse-frontend" the public address of the app (LoadBalancer Service, QR code)
  service account researchpulse-api-gke       runtime identity of the api pods via Workload Identity:
                                              read the data bucket, call Gemini on Vertex AI; no key file
  Workload Identity Federation for GitHub     GitHub Actions of ONE repository exchange their OIDC token for
  + service account researchpulse-github      the deployer account: push images, deploy to GKE. No key in GitHub.

Usage (src/deployment/README.md):
  pulumi login gs://<project>-pulumi-state
  pulumi stack init dev
  pulumi config set gcp:project <project>; pulumi config set gcp:region us-east1
  pulumi config set dataBucket gs://<bucket>/data
  pulumi up
"""

import pulumi
import pulumi_gcp as gcp

cfg = pulumi.Config()
project = pulumi.Config("gcp").require("project")
region = pulumi.Config("gcp").get("region") or "us-east1"
data_bucket = cfg.require("dataBucket")  # gs://<bucket>/<prefix>, the same value as DATA_BUCKET in .env
github_repo = cfg.get("githubRepo") or "jialingd/AC215_She-nonymous"
namespace = cfg.get("namespace") or "researchpulse"
cluster_name = cfg.get("clusterName") or "researchpulse"
bucket_name = data_bucket.removeprefix("gs://").split("/", 1)[0]

# ---------------------------------------------------------------- APIs
apis = [
    gcp.projects.Service(f"api-{s.split('.')[0]}", service=s, disable_on_destroy=False)
    for s in (
        "container.googleapis.com",          # GKE
        "compute.googleapis.com",            # static IP, load balancer
        "iam.googleapis.com",
        "iamcredentials.googleapis.com",     # Workload Identity (pods and GitHub) mint short-lived tokens
        "sts.googleapis.com",                # token exchange for Workload Identity Federation
        "artifactregistry.googleapis.com",
    )
]

# ---------------------------------------------------------------- cluster
# Autopilot: no node pools to size; each pod's resource requests decide the machines, and Workload Identity is
# always on (pool <project>.svc.id.goog). Scaling a Deployment up or down adds or removes capacity automatically.
cluster = gcp.container.Cluster(
    "researchpulse",
    name=cluster_name,
    location=region,
    enable_autopilot=True,
    deletion_protection=False,  # `pulumi destroy` after the course removes it
    release_channel=gcp.container.ClusterReleaseChannelArgs(channel="REGULAR"),
    opts=pulumi.ResourceOptions(depends_on=apis),
)

# public IP of the frontend's LoadBalancer Service; regional, because a Service LoadBalancer is regional
frontend_ip = gcp.compute.Address(
    "frontend-ip", name="researchpulse-frontend", region=region, opts=pulumi.ResourceOptions(depends_on=apis))


def sa_member(account: gcp.serviceaccount.Account) -> pulumi.Output[str]:
    return account.email.apply(lambda e: f"serviceAccount:{e}")


# ---------------------------------------------------------------- api runtime identity (Workload Identity)
api_sa = gcp.serviceaccount.Account(
    "api-gke", account_id="researchpulse-api-gke", display_name="ResearchPulse api on GKE (runtime)")
gcp.storage.BucketIAMMember(
    "api-bucket-read", bucket=bucket_name, role="roles/storage.objectViewer", member=sa_member(api_sa))
for role in ("roles/aiplatform.user", "roles/serviceusage.serviceUsageConsumer"):  # Gemini on Vertex AI
    gcp.projects.IAMMember(f"api-{role.split('/')[1]}", project=project, role=role, member=sa_member(api_sa))
# the Kubernetes service account <namespace>/api (src/deployment/k8s/api.yaml) may act as api_sa
gcp.serviceaccount.IAMMember(
    "api-workload-identity",
    service_account_id=api_sa.name,
    role="roles/iam.workloadIdentityUser",
    member=f"serviceAccount:{project}.svc.id.goog[{namespace}/api]",
    opts=pulumi.ResourceOptions(depends_on=[cluster]),  # the identity pool exists once the cluster does
)

# ---------------------------------------------------------------- GitHub Actions deployer (no key file)
pool = gcp.iam.WorkloadIdentityPool(
    "github", workload_identity_pool_id="github-actions", display_name="GitHub Actions",
    opts=pulumi.ResourceOptions(depends_on=apis))
provider = gcp.iam.WorkloadIdentityPoolProvider(
    "github",
    workload_identity_pool_id=pool.workload_identity_pool_id,
    workload_identity_pool_provider_id="github",
    display_name="GitHub OIDC",
    attribute_mapping={
        "google.subject": "assertion.sub",
        "attribute.repository": "assertion.repository",
        "attribute.ref": "assertion.ref",
    },
    attribute_condition=f"assertion.repository == '{github_repo}'",  # only this repository's workflows
    oidc=gcp.iam.WorkloadIdentityPoolProviderOidcArgs(issuer_uri="https://token.actions.githubusercontent.com"),
)
deployer = gcp.serviceaccount.Account(
    "github-deployer", account_id="researchpulse-github", display_name="ResearchPulse CI/CD (GitHub Actions)")
for role in (
    "roles/container.developer",        # kubectl apply / rollout / port-forward in the cluster
    "roles/artifactregistry.writer",    # promote images GHCR -> Artifact Registry
    "roles/compute.viewer",             # read the static IP for the deploy
):
    gcp.projects.IAMMember(f"deployer-{role.split('/')[1]}", project=project, role=role, member=sa_member(deployer))
gcp.storage.BucketIAMMember(  # CI bakes the fine-tuned query encoder from the bucket into the api image
    "deployer-bucket-read", bucket=bucket_name, role="roles/storage.objectViewer", member=sa_member(deployer))
gcp.serviceaccount.IAMMember(
    "deployer-wif",
    service_account_id=deployer.name,
    role="roles/iam.workloadIdentityUser",
    member=pool.name.apply(lambda n: f"principalSet://iam.googleapis.com/{n}/attribute.repository/{github_repo}"),
)

# ---------------------------------------------------------------- automated retraining (MS5, retrain.yml)
# The deployer submits the Vertex AI training pipeline as trainer-sa (created by scripts/setup_vertex_project.sh) in
# the project that has the training quota (pulumi config set vertexProject <id>; default: this project).
vertex_project = cfg.get("vertexProject") or project
trainer_sa = f"trainer-sa@{vertex_project}.iam.gserviceaccount.com"
gcp.projects.IAMMember(
    "deployer-vertex-user", project=vertex_project, role="roles/aiplatform.user", member=sa_member(deployer))
gcp.serviceaccount.IAMMember(
    "deployer-actas-trainer",
    service_account_id=f"projects/{vertex_project}/serviceAccounts/{trainer_sa}",
    role="roles/iam.serviceAccountUser",
    member=sa_member(deployer),
)

# ---------------------------------------------------------------- outputs (-> GitHub repository variables)
pulumi.export("cluster_name", cluster.name)
pulumi.export("cluster_location", cluster.location)
pulumi.export("frontend_ip", frontend_ip.address)
pulumi.export("app_url", frontend_ip.address.apply(lambda ip: f"http://{ip}"))
pulumi.export("api_service_account", api_sa.email)
pulumi.export("GCP_WIF_PROVIDER", provider.name)
pulumi.export("GCP_DEPLOY_SA", deployer.email)

# global static IP of the HTTPS Ingress (MS5), in a module of its own: src/deployment/https_ip.py
import https_ip  # noqa: E402, F401
