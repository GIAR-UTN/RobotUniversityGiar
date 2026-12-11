from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest as R
a=KaggleApi(); a.authenticate()
with a.build_kaggle_client() as c:
    for slug,v in (("walk-two","1"),("walk-two","2"),("walk-two",None),("walk-far",None)):
        r=R(); r.user_name="jostabuyo"; r.kernel_slug="rugiar-antagonist-"+slug
        if v: r.version_label=v
        try:
            s=c.kernels.kernels_api_client.get_kernel_session_status(r); print(slug,v,s.status,s.failure_message)
        except Exception as e: print(slug,v,"ERR",str(e)[:200])
