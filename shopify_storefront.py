# shopify_storefront.py
#
# Shopify Storefront API token minting. (The in-chat cart/checkout tool that
# used it was removed: the AI now only answers questions and shares links.) Deliberately separate from
# shopify_client.py's Admin API graphql() helper: the Storefront API is a
# different endpoint (no /admin/ prefix) with a different auth header
# (X-Shopify-Storefront-Access-Token, not X-Shopify-Access-Token) — and it's
# the ONLY Shopify-compliant way to actually collect payment for a widget
# embedded on a merchant's live storefront (Shopify's API License §2.3.18
# prohibits an app-hosted alternative to Shopify Checkout there). This must
# never be conflated with shop.py's Razorpay-based WhatsApp checkout, which
# stays compliant only because WhatsApp isn't "on" the Shopify storefront.


def mint_storefront_token(shop_domain: str, access_token: str) -> str:
    """Called once from shopify_oauth.py right after connecting — uses the
    Admin API (the token we already have) to create the separate Storefront
    API token this module needs for cart building."""
    from shopify_client import graphql

    mutation = """
        mutation storefrontAccessTokenCreate($input: StorefrontAccessTokenInput!) {
          storefrontAccessTokenCreate(input: $input) {
            storefrontAccessToken { accessToken }
            userErrors { field message }
          }
        }
    """
    data = graphql(shop_domain, access_token, mutation, {"input": {"title": "Askzavo Chat Widget"}})
    result = data["storefrontAccessTokenCreate"]
    errors = result.get("userErrors") or []
    if errors:
        raise ValueError(f"Could not create Storefront API token: {'; '.join(e['message'] for e in errors)}")
    return result["storefrontAccessToken"]["accessToken"]
