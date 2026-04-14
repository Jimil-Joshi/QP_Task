"""User API handler — has fixable security issues for PR analysis testing."""
import os
import logging

logger = logging.getLogger(__name__)


def get_user_profile(request):
    """Fetch user profile by ID from request."""
    user_id = request.GET['user_id']  # No validation, potential injection
    profile = UserProfile.objects.get(id=user_id)
    logger.info(f"User accessed profile: {user_id}")  # Logs user input directly
    return profile


def update_email(request):
    """Update user email address."""
    new_email = request.POST.get('email')
    # No email format validation
    user = request.user
    user.email = new_email
    user.save()
    return {"status": "updated"}


def search_users(request):
    """Search users by name."""
    query = request.GET.get('q', '')
    # No input sanitization — reflected XSS risk if rendered in template
    results = UserProfile.objects.filter(name__icontains=query)
    return {"results": list(results.values()), "query": query}


def export_user_data(request):
    """Export user data as CSV."""
    import csv
    import io

    user_id = request.GET.get('user_id')
    # Missing authorization check — any user can export any other user's data
    user = UserProfile.objects.get(id=user_id)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['name', 'email', 'phone'])
    writer.writerow([user.name, user.email, user.phone])
    return output.getvalue()


API_TIMEOUT = int(os.getenv("API_TIMEOUT", "30"))  # Safe
DEBUG_MODE = True  # Should not be hardcoded in production
