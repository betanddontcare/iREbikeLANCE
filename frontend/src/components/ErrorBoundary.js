import React from 'react';
import { AlertCircle } from 'lucide-react';

// Shows the reason instead of an empty page when a part of the page fails
class ErrorBoundary extends React.Component {
  constructor(props) { 
    super(props); 
    this.state = { hasError: false, error: null, errorInfo: null }; 
  }
  
  static getDerivedStateFromError(error) { 
    return { hasError: true }; 
  }
  
  componentDidCatch(error, errorInfo) { 
    console.error('❌ React Error Boundary:', error, errorInfo); 
    this.setState({ error, errorInfo }); 
  }
  
  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-red-50 flex items-center justify-center p-4">
          <div className="bg-white rounded-lg shadow-lg p-6 max-w-2xl w-full">
            <div className="flex items-center mb-4">
              <AlertCircle className="h-8 w-8 text-red-500 mr-3" />
              <h1 className="text-xl font-bold text-red-800">Application Error</h1>
            </div>
            <p className="text-gray-700 mb-4">An error occurred in the application. Please check the console or try reloading.</p>
            <details className="bg-gray-50 rounded p-4 text-sm">
              <summary className="cursor-pointer font-medium text-gray-800 mb-2">Error Details</summary>
              <pre className="whitespace-pre-wrap text-red-600">{this.state.error?.toString()}</pre>
              <pre className="whitespace-pre-wrap text-gray-600 mt-2">{this.state.errorInfo?.componentStack}</pre>
            </details>
            <button 
              onClick={() => window.location.reload()} 
              className="mt-4 bg-blue-600 text-white px-4 py-2 rounded hover:bg-blue-700"
            >
              Reload Application
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default ErrorBoundary;
