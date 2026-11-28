# AWS Secure Access using IAM Roles and Boto3

## Objective

Demonstrate secure access to Amazon S3 from a Python application without hardcoding AWS credentials.

## Technologies

- Python
- Boto3
- AWS CLI
- Amazon EC2
- Amazon S3
- AWS IAM
- AWS STS
- Amazon Linux 2023
- WSL2

## Architecture

**Local development:**

Python application → AWS credential provider chain → AWS credentials profile → Amazon S3

**Cloud deployment:**

Python application on EC2 → Instance Metadata Service → Temporary IAM role credentials → Amazon S3

## Implementation

Two authentication scenarios were successfully tested:

1. Local Python application accessing two AWS accounts through named AWS profiles.
2. Python application running on EC2 using an IAM role attached through an instance profile.

The EC2 application successfully accessed S3 without manually configuring access keys.

## Running the application

Create and activate a Python virtual environment.

Install dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python s3_list_buckets.py

For local execution, configure an authorised AWS credential profile. For EC2 execution, attach an appropriate IAM role through an instance profile.

## Security considerations

- Avoid hardcoded credentials.
- Prefer temporary STS credentials over permanent access keys.
- Apply the principle of least privilege.
- Separate role trust policies from permissions policies.
- Allow the AWS SDK to discover and refresh temporary credentials automatically.

## Engineering management perspective

Using workload identities instead of permanent access keys reduces operational overhead, manual key rotation and credential exposure.

For applications running outside AWS, IAM Roles Anywhere and workload identity federation are potential architectural alternatives. These were explored conceptually but not implemented in this lab.

## Resource cleanup

- EC2 instance terminated.
- EBS volume cleanup confirmed.
- No persistent compute resources retained.

## Learning outcomes

- AWS credential provider chain
- IAM roles and instance profiles
- STS temporary credentials
- Authentication versus authorisation
- Secure workload identity management
- AWS resource lifecycle and cost awareness

## Status

Completed and validated through practical experiments on 28 November 2026.