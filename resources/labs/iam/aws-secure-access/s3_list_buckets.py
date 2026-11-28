import boto3


session = boto3.Session(profile_name="shri-lab")
#sts = boto3.client("sts")
sts = session.client("sts")
print(sts.get_caller_identity())

s3 = session.client("s3") # create S3 service client

response = s3.list_buckets()  # Make an AWS API request 

buckets_list = response['Buckets'] 

print(buckets_list)